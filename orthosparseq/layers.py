"""OrthoSparseQ layers: Track A (SC-SLL 1-Lipschitz) and Track B (Decoupled + LipsFormer)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .activations import DecoupledCReLU, DecoupledCST
from .quant import CoupledDeadZoneQuantizer


class CenterNorm(nn.Module):
    """Mean-centered norm with bounded positive scale and no unconstrained shift."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        gamma_min: float = 0.25,
        gamma_max: float = 4.0,
        channel_first: bool = False,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.channel_first = channel_first
        self.raw_scale = nn.Parameter(torch.zeros(num_features))

    @property
    def scale(self) -> torch.Tensor:
        # Smoothly bounded positive scale in [gamma_min, gamma_max].
        return self.gamma_min + (self.gamma_max - self.gamma_min) * torch.sigmoid(
            self.raw_scale - math.log((self.gamma_max - 1.0) / (1.0 - self.gamma_min))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.channel_first:
            mean = x.mean(dim=1, keepdim=True)
            centered = x - mean
            rms = centered.pow(2).mean(dim=1, keepdim=True).add(self.eps).sqrt()
            s = self.scale.view(1, -1, *([1] * (x.ndim - 2)))
            return (centered / rms) * s
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        rms = centered.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (centered / rms) * self.scale


class DecoupledLinear(nn.Module):
    """Bias-free linear layer with optional W4 weight fake-quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_bits: int | None = None,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        nn.init.orthogonal_(self.linear.weight)
        self.w_quant = (
            CoupledDeadZoneQuantizer(bits=weight_bits, per_channel=True, ch_axis=0)
            if weight_bits is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w_quant(self.linear.weight) if self.w_quant is not None else self.linear.weight
        return F.linear(x, w, None)


class DecoupledConv2d(nn.Module):
    """Bias-free Conv2d with optional W4 weight fake-quantization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        weight_bits: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        nn.init.orthogonal_(self.conv.weight)
        self.w_quant = (
            CoupledDeadZoneQuantizer(bits=weight_bits, per_channel=True, ch_axis=0)
            if weight_bits is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w_quant(self.conv.weight) if self.w_quant is not None else self.conv.weight
        return F.conv2d(
            x,
            w,
            None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.conv.groups,
        )


class SCSLLLinear(nn.Module):
    """Track A: Provably 1-Lipschitz Sparse-Clipped SDP-Lipschitz Linear Residual Block."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        activation: str = "cst",
        init_sparsity: float = 0.75,
        weight_bits: int | None = None,
        act_bits: int | None = None,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.weight = nn.Parameter(torch.empty(hidden_dim, dim))
        nn.init.orthogonal_(self.weight)
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.q_raw = nn.Parameter(torch.zeros(hidden_dim))
        self.w_quant = (
            CoupledDeadZoneQuantizer(bits=weight_bits, per_channel=True, ch_axis=0)
            if weight_bits is not None
            else None
        )
        act_cls = DecoupledCST if activation == "cst" else DecoupledCReLU
        self.act = act_cls(hidden_dim, init_sparsity=init_sparsity, quant_bits=act_bits)

    def _compute_t_inv(self, w: torch.Tensor) -> torch.Tensor:
        q = torch.exp(self.q_raw.clamp(-5.0, 5.0))
        wwt_abs = (w @ w.t()).abs()
        # T_i = sum_j |(W W^T)_{ij}| * q_j / q_i
        t_diag = (wwt_abs @ q) / q
        return 1.0 / t_diag.clamp(min=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w_quant(self.weight) if self.w_quant is not None else self.weight
        t_inv = self._compute_t_inv(w)
        z = F.linear(x, w, self.bias)
        h = self.act(z)
        res = F.linear(h * t_inv, w.t(), None)
        return x - 2.0 * res


class SCSLLBlock2d(nn.Module):
    """Track A: Provably 1-Lipschitz Sparse-Clipped SDP-Lipschitz Conv2d Residual Block."""

    def __init__(
        self,
        channels: int,
        hidden_channels: int | None = None,
        kernel_size: int = 3,
        activation: str = "cst",
        init_sparsity: float = 0.75,
        weight_bits: int | None = None,
        act_bits: int | None = None,
    ) -> None:
        super().__init__()
        hidden_channels = hidden_channels or channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.weight = nn.Parameter(
            torch.empty(hidden_channels, channels, kernel_size, kernel_size)
        )
        nn.init.orthogonal_(self.weight)
        self.bias = nn.Parameter(torch.zeros(hidden_channels))
        self.q_raw = nn.Parameter(torch.zeros(hidden_channels))
        self.w_quant = (
            CoupledDeadZoneQuantizer(bits=weight_bits, per_channel=True, ch_axis=0)
            if weight_bits is not None
            else None
        )
        act_cls = DecoupledCST if activation == "cst" else DecoupledCReLU
        self.act = act_cls(hidden_channels, init_sparsity=init_sparsity, quant_bits=act_bits)

    def _compute_t_inv(self, w: torch.Tensor) -> torch.Tensor:
        q = torch.exp(self.q_raw.clamp(-5.0, 5.0))
        # Kernel of W W^T has shape (hidden_channels, hidden_channels, 2k-1, 2k-1).
        k_wwt = F.conv2d(w, w, padding=self.kernel_size - 1)
        row_abs = k_wwt.abs().sum(dim=(2, 3))
        t_diag = (row_abs @ q) / q
        return (1.0 / t_diag.clamp(min=1e-6)).view(1, -1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w_quant(self.weight) if self.w_quant is not None else self.weight
        t_inv = self._compute_t_inv(w)
        z = F.conv2d(x, w, self.bias, padding=self.padding)
        h = self.act(z)
        res = F.conv_transpose2d(h * t_inv, w, padding=self.padding)
        return x - 2.0 * res


class SCSA(nn.Module):
    """LipsFormer Scaled Cosine Similarity Attention for Track B Vision Transformers."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        eps: float = 1e-6,
        weight_bits: int | None = None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps

        self.qkv = DecoupledLinear(dim, dim * 3, weight_bits=weight_bits)
        self.proj = DecoupledLinear(dim, dim, weight_bits=weight_bits)
        self.logit_scale = nn.Parameter(torch.full((1, num_heads, 1, 1), math.log(10.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q_norm = q / q.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        k_norm = k / k.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        v_norm = v / v.norm(dim=-1, keepdim=True).clamp(min=self.eps)

        scale = self.logit_scale.exp().clamp(max=100.0)
        attn = (q_norm @ k_norm.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v_norm).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)
