"""Bias-decoupled, dead-gradient-free, quantization-coupled dead-zone activations."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(y: float) -> float:
    """Inverse of softplus(x) = ln(1 + exp(x)) for y > 0."""
    y = max(float(y), 1e-4)
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def _norm_ppf(p: float) -> float:
    """Standard normal inverse CDF via erfinv."""
    p = min(max(p, 1e-5), 1.0 - 1e-5)
    return math.sqrt(2.0) * float(torch.erfinv(torch.tensor(2.0 * p - 1.0)).item())


class _SoftCReLUSurrogate(torch.autograd.Function):
    """Numerically exact Softplus-Difference forward & cancellation-free backward."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor, beta: float
    ) -> torch.Tensor:
        a = x - tau
        b = a - gamma
        ctx.save_for_backward(a, b)
        ctx.beta = beta
        ctx.tau_shape = tau.shape
        ctx.gamma_shape = gamma.shape
        return (F.softplus(beta * a) - F.softplus(beta * b)) / beta

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors
        beta = ctx.beta
        ba = beta * a
        bb = beta * b
        # Avoid 1 - 1 catastrophic cancellation when both ba, bb > 0:
        # sigmoid(ba) - sigmoid(bb) == sigmoid(-bb) - sigmoid(-ba).
        pos_mask = bb > 0
        dx_pos = torch.sigmoid(-bb) - torch.sigmoid(-ba)
        dx_neg = torch.sigmoid(ba) - torch.sigmoid(bb)
        dx_factor = torch.where(pos_mask, dx_pos, dx_neg).clamp(min=0.0, max=1.0)
        sb = torch.sigmoid(bb)

        gx = grad_out * dx_factor
        gtau = -(grad_out * dx_factor)
        ggamma = grad_out * sb

        def _reduce_to(g: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
            dims = [i for i, (gs, ts) in enumerate(zip(g.shape, target_shape)) if ts == 1 and gs != 1]
            return g.sum(dim=dims, keepdim=True) if dims else g

        return gx, _reduce_to(gtau, ctx.tau_shape), _reduce_to(ggamma, ctx.gamma_shape), None


def _soft_crelu(x: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor, beta: float) -> torch.Tensor:
    """Temperature-scaled Softplus-Difference surrogate for CReLU (1-Lipschitz, non-zero grads everywhere)."""
    return _SoftCReLUSurrogate.apply(x, tau, gamma, beta)


def soft_density(
    x: torch.Tensor,
    tau: torch.Tensor,
    beta: float = 5.0,
    symmetric: bool = False,
) -> torch.Tensor:
    """Differentiable proxy for active (non-zero) fraction per layer."""
    psi = x.abs() if symmetric else x
    return torch.sigmoid(beta * (psi - tau)).mean()


class _BaseDecoupledActivation(nn.Module):
    """Shared parameterization for DecoupledCReLU and DecoupledCST."""

    symmetric: bool = False

    def __init__(
        self,
        num_channels: int,
        init_sparsity: float = 0.75,
        init_gamma: float = 2.0,
        gamma_min: float = 0.25,
        beta: float = 2.0,
        quant_bits: int | None = None,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.gamma_min = float(gamma_min)
        self.beta = float(beta)
        self.quant_bits = quant_bits

        if self.symmetric:
            tau0 = _norm_ppf((1.0 + init_sparsity) / 2.0)
        else:
            tau0 = _norm_ppf(init_sparsity)
        tau0 = max(tau0, 0.05)

        theta_tau_val = _inv_softplus(tau0)
        theta_gamma_val = _inv_softplus(max(init_gamma - self.gamma_min, 0.05))

        self.theta_tau = nn.Parameter(torch.full((num_channels,), theta_tau_val))
        self.theta_gamma = nn.Parameter(torch.full((num_channels,), theta_gamma_val))
        self.register_buffer("last_density", torch.tensor(1.0 - init_sparsity))
        self.last_soft_density: torch.Tensor | None = None
        self.bpda_eval: bool = False

    @property
    def tau(self) -> torch.Tensor:
        return F.softplus(self.theta_tau)

    @property
    def gamma(self) -> torch.Tensor:
        return F.softplus(self.theta_gamma) + self.gamma_min

    def set_beta(self, beta: float) -> None:
        self.beta = float(beta)

    def set_bpda(self, enabled: bool) -> None:
        self.bpda_eval = bool(enabled)

    def _broadcast(self, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return p.view(1, -1)
        if x.ndim == 3:
            return p.view(1, 1, -1)
        if x.ndim == 4:
            return p.view(1, -1, 1, 1)
        shape = [1] * x.ndim
        shape[1] = -1
        return p.view(*shape)

    def _hard(self, x: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _soft(self, x: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _quantize(self, y: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        if self.quant_bits is None:
            return y
        qp = (2 ** (self.quant_bits - 1) - 1) if self.symmetric else (2**self.quant_bits - 1)
        step = gamma / qp
        # Zero maps identically to 0 on a zero-point-free grid.
        y_scaled = y / step
        y_q = (y_scaled.round() - y_scaled).detach() + y_scaled
        return y_q * step

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tau = self._broadcast(self.tau, x)
        gamma = self._broadcast(self.gamma, x)

        y_hard = self._hard(x, tau, gamma)
        if self.training or self.bpda_eval:
            y_soft = self._soft(x, tau, gamma)
            y = (y_hard - y_soft).detach() + y_soft
            self.last_soft_density = (
                soft_density(x, tau, beta=self.beta, symmetric=self.symmetric)
                if self.training
                else None
            )
        else:
            y = y_hard
            self.last_soft_density = None

        y = self._quantize(y, gamma)
        with torch.no_grad():
            self.last_density = (y_hard != 0).float().mean()
        return y


class DecoupledCReLU(_BaseDecoupledActivation):
    """Unsigned bias-decoupled Clipped Shifted ReLU in [0, gamma_i]."""

    symmetric = False

    def _hard(self, x: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        return torch.clamp(F.relu(x - tau), max=gamma)

    def _soft(self, x: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        return _soft_crelu(x, tau, gamma, self.beta)


class DecoupledCST(_BaseDecoupledActivation):
    """Zero-mean symmetric Clipped Soft Thresholding in [-gamma_i, gamma_i]."""

    symmetric = True

    def _hard(self, x: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.clamp(F.relu(x.abs() - tau), max=gamma)

    def _soft(self, x: torch.Tensor, tau: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        return _soft_crelu(x, tau, gamma, self.beta) - _soft_crelu(-x, tau, gamma, self.beta)
