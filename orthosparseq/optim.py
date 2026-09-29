"""Muon (Newton-Schulz spectral steepest descent) + AdamW hybrid optimizer."""

import math
import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization of a 2D gradient/momentum matrix."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16() if g.is_cuda else g.float()
    if x.shape[0] > x.shape[1]:
        x = x.t()
        transposed = True
    else:
        transposed = False
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.t()
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.t()
    return x.to(g.dtype)


class Muon(Optimizer):
    """Muon optimizer for 2D/4D matrix weights with AdamW fallback for 1D/scalar params."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        adamw_lr: float | None = None,
        momentum: float = 0.95,
        weight_decay: float = 1e-4,
        ns_steps: int = 5,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=lr,
            adamw_lr=lr if adamw_lr is None else adamw_lr,
            use_muon=True,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            adamw_lr = group.get("adamw_lr", lr)
            use_muon_group = group.get("use_muon", True)
            mu = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            b1, b2 = group["adamw_betas"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                # Exclude 1D params, singleton-dim tensors (e.g., SCSA logit_scale), and head/opt-out groups.
                is_true_matrix = (
                    use_muon_group
                    and p.ndim >= 2
                    and min(p.shape[0], p.numel() // p.shape[0]) > 1
                )
                if is_true_matrix:
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(mu).add_(g)
                    update_in = g + mu * buf  # Nesterov lookahead
                    mat = update_in.reshape(p.shape[0], -1)
                    orth = zeropower_via_newtonschulz5(mat, steps=ns_steps).reshape_as(p)
                    scale = 0.2 * math.sqrt(max(mat.shape[0], mat.shape[1]))
                    if wd != 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)
                    m_hat = m / (1 - b1 ** state["step"])
                    v_hat = v / (1 - b2 ** state["step"])
                    if wd != 0:
                        p.mul_(1.0 - adamw_lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-adamw_lr)
        return loss


def split_muon_param_groups(
    model,
    muon_lr: float = 1e-3,
    adamw_lr: float = 1e-3,
    exclude_substrings: tuple[str, ...] = ("head", "patch_embed", "pos_embed", "logit_scale"),
) -> list[dict]:
    """Separate 2D+ hidden matrix weights (Muon) from heads/embeddings/1D/scalars (AdamW)."""
    muon_params, adamw_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_excluded = any(tok in name.lower() for tok in exclude_substrings)
        is_matrix = p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) > 1
        if is_matrix and not is_excluded:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    groups = []
    if muon_params:
        groups.append({"params": muon_params, "lr": muon_lr, "adamw_lr": adamw_lr, "use_muon": True})
    if adamw_params:
        groups.append({"params": adamw_params, "lr": muon_lr, "adamw_lr": adamw_lr, "use_muon": False})
    return groups
