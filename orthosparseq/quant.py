"""Quantization helpers and Grouped Randomized Hadamard transforms."""

import math
import torch
import torch.nn as nn


def _sylvester_hadamard(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Construct normalized Sylvester Hadamard matrix of power-of-2 size n."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def grouped_hadamard_matrix(
    dim: int,
    group_size: int = 64,
    seed: int = 42,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    """Build orthogonal block-diagonal Grouped Randomized Hadamard matrix R_GH."""
    if dim % group_size != 0:
        raise ValueError(f"dim ({dim}) must be divisible by group_size ({group_size})")
    num_groups = dim // group_size
    h_base = _sylvester_hadamard(group_size, device=device, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (num_groups, group_size), generator=gen) * 2 - 1).to(
        device=device, dtype=dtype
    )
    blocks = [h_base * signs[g].unsqueeze(0) for g in range(num_groups)]
    return torch.block_diag(*blocks)


@torch.no_grad()
def folded_grouped_hadamard_weights(
    w_in: torch.Tensor,
    w_out: torch.Tensor | None = None,
    group_size: int = 64,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fold R_GH offline into dense pre-linear stream: W_in <- W_in R^T, W_out <- R W_out."""
    in_dim = w_in.shape[1]
    r_gh = grouped_hadamard_matrix(
        in_dim, group_size=group_size, seed=seed, device=w_in.device, dtype=w_in.dtype
    )
    w_in_rot = w_in @ r_gh.t()
    w_out_rot = (r_gh @ w_out) if w_out is not None else None
    return w_in_rot, w_out_rot


class CoupledDeadZoneQuantizer(nn.Module):
    """Symmetric per-channel/per-tensor STE fake quantizer for weights (INT4/INT8)."""

    def __init__(self, bits: int = 4, per_channel: bool = True, ch_axis: int = 0) -> None:
        super().__init__()
        self.bits = bits
        self.per_channel = per_channel
        self.ch_axis = ch_axis
        self.qmax = 2 ** (bits - 1) - 1

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        if self.bits >= 16:
            return w
        if self.per_channel:
            reduce_dims = [d for d in range(w.ndim) if d != self.ch_axis]
            scale = w.detach().abs().amax(dim=reduce_dims, keepdim=True) / self.qmax
        else:
            scale = w.detach().abs().max() / self.qmax
        scale = scale.clamp(min=1e-8)
        w_scaled = w / scale
        w_q = torch.clamp(w_scaled, -self.qmax, self.qmax)
        w_q = (w_q.round() - w_q).detach() + w_q
        return w_q * scale
