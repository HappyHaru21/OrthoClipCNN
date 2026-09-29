"""Sparsity budget losses and orthogonal/Toeplitz regularizers."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MACSparsityBudgetLoss(nn.Module):
    """Differentiable MAC-weighted target sparsity loss + Square-Hoyer regularizer."""

    def __init__(
        self,
        target_sparsity: float = 0.75,
        lambda_budget: float = 1.0,
        lambda_hoyer: float = 1e-3,
    ) -> None:
        super().__init__()
        self.target_density = 1.0 - float(target_sparsity)
        self.lambda_budget = float(lambda_budget)
        self.lambda_hoyer = float(lambda_hoyer)

    def forward(
        self,
        soft_densities: list[torch.Tensor],
        layer_macs: list[float],
        activations: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        total_macs = max(sum(layer_macs), 1.0)
        weighted_density = sum(
            (mac / total_macs) * d for mac, d in zip(layer_macs, soft_densities)
        )
        loss = self.lambda_budget * (weighted_density - self.target_density) ** 2

        if activations and self.lambda_hoyer > 0.0:
            hoyer_terms = []
            for act in activations:
                flat = act.reshape(act.shape[0], -1)
                l1 = flat.abs().sum(dim=1)
                l2_sq = (flat * flat).sum(dim=1) + 1e-8
                hoyer_terms.append(((l1 * l1) / l2_sq).mean() / flat.shape[1])
            loss = loss + self.lambda_hoyer * (sum(hoyer_terms) / len(hoyer_terms))
        return loss


def parseval_loss(
    weights: list[torch.Tensor],
    c_max: float = 1.5,
) -> torch.Tensor:
    """Scale-decoupled Parseval orthogonality penalty ||W^T W / c^2 - I||_F^2."""
    total = torch.zeros((), device=weights[0].device, dtype=weights[0].dtype)
    for w in weights:
        w2d = w.reshape(w.shape[0], -1)
        m, n = w2d.shape
        gram = (w2d @ w2d.t()) if m <= n else (w2d.t() @ w2d)
        k = gram.shape[0]
        # Optimal least-squares scale c^2 = tr(gram) / k, softly capped at c_max^2.
        c_sq = (torch.trace(gram).detach() / k).clamp(min=1e-4, max=c_max * c_max)
        eye = torch.eye(k, device=w.device, dtype=w.dtype)
        total = total + F.mse_loss(gram / c_sq, eye, reduction="sum")
    return 0.5 * total


def ocnn_toeplitz_loss(kernels: list[torch.Tensor], c_max: float = 1.5) -> torch.Tensor:
    """Wang et al. (2020) kernel self-convolution penalty for Conv2D Toeplitz orthogonality."""
    total = torch.zeros((), device=kernels[0].device, dtype=kernels[0].dtype)
    for k in kernels:
        c_out, c_in, kh, kw = k.shape
        if kh != kw:
            continue
        ker = k if c_out <= c_in else k.transpose(0, 1)
        c = ker.shape[0]
        conv = F.conv2d(ker, ker, padding=kh - 1)
        target = torch.zeros_like(conv)
        center = kh - 1
        idx = torch.arange(c, device=k.device)
        c_sq = (conv[idx, idx, center, center].detach().mean()).clamp(
            min=1e-4, max=c_max * c_max
        )
        target[idx, idx, center, center] = c_sq
        total = total + F.mse_loss(conv / c_sq, target / c_sq, reduction="sum")
    return 0.5 * total
