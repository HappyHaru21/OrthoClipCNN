"""Local RTX 3050 diagnostic suite: gradient flow, rotation-sparsity anti-synergy, and Lipschitz stress test."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from orthosparseq import (
    DecoupledCReLU,
    DecoupledCST,
    CoupledDeadZoneQuantizer,
    grouped_hadamard_matrix,
    folded_grouped_hadamard_weights,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def diag_dead_gradients():
    """Compare parameter gradient coverage of naive OrthoClipCNN vs Decoupled-CReLU/CST."""
    xs = torch.linspace(-4.0, 6.0, 200)
    # Naive hard min(max(0, x - tau), gamma)
    tau_n = torch.tensor(1.0, requires_grad=True)
    gam_n = torch.tensor(2.0, requires_grad=True)
    grads_naive_tau, grads_naive_gam = [], []
    for xv in xs:
        y = torch.clamp(F.relu(xv - tau_n), max=gam_n)
        y.backward()
        grads_naive_tau.append(float(tau_n.grad.item()))
        grads_naive_gam.append(float(gam_n.grad.item()))
        tau_n.grad.zero_()
        gam_n.grad.zero_()

    act = DecoupledCReLU(1, init_sparsity=0.84, init_gamma=2.0, beta=4.0)
    act.train()
    grads_soft_tau, grads_soft_gam = [], []
    for xv in xs:
        y = act(xv.view(1, 1))
        y.backward()
        grads_soft_tau.append(float(act.theta_tau.grad.item()))
        grads_soft_gam.append(float(act.theta_gamma.grad.item()))
        act.zero_grad()

    return {
        "x": xs.tolist(),
        "naive_tau": grads_naive_tau,
        "naive_gam": grads_naive_gam,
        "soft_tau": grads_soft_tau,
        "soft_gam": grads_soft_gam,
        "naive_tau_nonzero_frac": sum(g != 0 for g in grads_naive_tau) / len(xs),
        "soft_tau_nonzero_frac": sum(g != 0 for g in grads_soft_tau) / len(xs),
        "naive_gam_nonzero_frac": sum(g != 0 for g in grads_naive_gam) / len(xs),
        "soft_gam_nonzero_frac": sum(g != 0 for g in grads_soft_gam) / len(xs),
    }


def _w4_quant_tensor(y: torch.Tensor, gamma: torch.Tensor, symmetric: bool) -> torch.Tensor:
    qp = 7.0 if symmetric else 15.0
    step = gamma / qp
    return torch.clamp((y / step).round(), -qp if symmetric else 0.0, qp) * step


@torch.no_grad()
def diag_12layer_stress_test(device: torch.device):
    """12-layer residual stack testing W4A4 error, sparsity, and spectral-aligned amplification."""
    torch.manual_seed(42)
    dim, depth, alpha, batch = 256, 12, 0.25, 256
    # Dense residual input with 12x-15x persistent channel outliers
    x0 = torch.randn(batch, dim, device=device)
    x0[:, :8] *= 14.0

    # Worst-case spectrally concentrated weights (k_eff=16 vs k_eff=256 at equal ||W||_F = sqrt(dim))
    def make_weights(orthogonal: bool):
        ws = []
        for _ in range(depth):
            w = torch.randn(dim, dim, device=device)
            u, _, vh = torch.linalg.svd(w, full_matrices=False)
            if orthogonal:
                s = torch.ones(dim, device=device)
            else:
                s = torch.zeros(dim, device=device)
                s[:16] = (dim / 16.0) ** 0.5
            ws.append((u * s) @ vh)
        return ws

    w_orth = make_weights(True)
    w_conc = make_weights(False)
    r_gh = grouped_hadamard_matrix(dim, group_size=64, seed=7, device=device)
    r_full = grouped_hadamard_matrix(dim, group_size=dim, seed=7, device=device)
    wq = CoupledDeadZoneQuantizer(bits=4, per_channel=True, ch_axis=0)

    def run_stack(ws, mode: str, quant: bool, eps: torch.Tensor | None = None):
        x = x0 if eps is None else x0 + eps
        sparsities = []
        for l, w in enumerate(ws):
            w_eff = wq(w) if quant else w
            if mode == "folded_gh_crelu" or mode == "folded_gh_cst":
                w_rot, _ = folded_grouped_hadamard_weights(w_eff, group_size=64, seed=7 + l)
                xr = x @ grouped_hadamard_matrix(dim, 64, 7 + l, device=device).t()
                z = xr @ w_rot.t()
            else:
                z = x @ w_eff.t()

            # RMSNorm before non-linearity
            z = z / (z.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()

            if mode == "relu":
                h = F.relu(z)
                if quant:
                    h = _w4_quant_tensor(h, h.amax(dim=0, keepdim=True).clamp(min=1e-4), False)
            elif mode == "post_wh_relu":
                h = F.relu(z) @ r_full.t()
                if quant:
                    h = _w4_quant_tensor(h, h.abs().amax(dim=0, keepdim=True).clamp(min=1e-4), True)
            elif mode == "shifted_unclipped":
                h = F.relu(z - 0.84)
                if quant:
                    h = _w4_quant_tensor(h, h.amax(dim=0, keepdim=True).clamp(min=1e-4), False)
            elif mode == "folded_gh_crelu":
                h = torch.clamp(F.relu(z - 0.84), max=2.0)
                if quant:
                    h = _w4_quant_tensor(h, torch.full((1, dim), 2.0, device=device), False)
            elif mode == "folded_gh_cst":
                h = torch.sign(z) * torch.clamp(F.relu(z.abs() - 1.28), max=2.0)
                if quant:
                    h = _w4_quant_tensor(h, torch.full((1, dim), 2.0, device=device), True)
            sparsities.append((h == 0).float().mean().item() * 100.0)
            x = x + alpha * h
        return x, sum(sparsities) / len(sparsities)

    # Worst-case spectral direction along layer-0 top right singular vector
    _, _, vh0 = torch.linalg.svd(w_conc[0], full_matrices=False)
    eps_iso = torch.randn_like(x0)
    eps_iso = 0.2 * eps_iso / eps_iso.norm(dim=-1, keepdim=True)
    eps_spec = 0.2 * vh0[0].unsqueeze(0).expand_as(x0)

    configs = [
        ("Conc W + ReLU", w_conc, "relu"),
        ("Orth W + Post-WH ReLU", w_orth, "post_wh_relu"),
        ("Conc W + Shifted ReLU", w_conc, "shifted_unclipped"),
        ("OrthoSparseQ (CReLU)", w_orth, "folded_gh_crelu"),
        ("OrthoSparseQ (CST)", w_orth, "folded_gh_cst"),
    ]

    rows = []
    for name, ws, mode in configs:
        y_fp, sp_fp = run_stack(ws, mode, quant=False)
        y_q, sp_q = run_stack(ws, mode, quant=True)
        rel_err = ((y_fp - y_q).norm(dim=-1) / y_fp.norm(dim=-1)).mean().item()

        y_iso_fp, _ = run_stack(ws, mode, False, eps_iso)
        y_iso_q, _ = run_stack(ws, mode, True, eps_iso)
        amp_iso_fp = ((y_iso_fp - y_fp).norm(dim=-1) / 0.2).mean().item()
        amp_iso_q = ((y_iso_q - y_q).norm(dim=-1) / 0.2).mean().item()

        y_sp_fp, _ = run_stack(ws, mode, False, eps_spec)
        y_sp_q, _ = run_stack(ws, mode, True, eps_spec)
        amp_sp_fp = ((y_sp_fp - y_fp).norm(dim=-1) / 0.2).mean().item()
        amp_sp_q = ((y_sp_q - y_q).norm(dim=-1) / 0.2).mean().item()

        rows.append(
            {
                "name": name,
                "sparsity_fp_pct": round(sp_fp, 2),
                "sparsity_w4_pct": round(sp_q, 2),
                "w4a4_rel_error": round(rel_err, 4),
                "iso_amp_fp": round(amp_iso_fp, 3),
                "iso_amp_w4": round(amp_iso_q, 3),
                "spec_amp_fp": round(amp_sp_fp, 3),
                "spec_amp_w4": round(amp_sp_q, 3),
            }
        )
    return rows


def plot_diagnostics(grad_data: dict, stress_rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # Panel 1: Dead gradient fix
    ax = axes[0]
    ax.plot(grad_data["x"], grad_data["naive_tau"], "--", label="Naive OrthoClipCNN d/dtau", linewidth=2)
    ax.plot(grad_data["x"], grad_data["soft_tau"], label="Softplus-STE d/dtheta_tau", linewidth=2)
    ax.set_title("Dead-Gradient Fix (Threshold)")
    ax.set_xlabel("Pre-activation x")
    ax.set_ylabel("Gradient")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 2: Sparsity vs W4A4 Error
    ax = axes[1]
    names = [r["name"] for r in stress_rows]
    sp = [r["sparsity_w4_pct"] for r in stress_rows]
    err = [r["w4a4_rel_error"] for r in stress_rows]
    colors = ["#999999", "#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
    ax.scatter(sp, err, s=110, c=colors, zorder=3)
    for n, x, y in zip(names, sp, err):
        ax.annotate(n, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    ax.set_title("12L W4A4 Error vs. Sparsity")
    ax.set_xlabel("W4A4 Activation Sparsity (%)")
    ax.set_ylabel("Relative W4A4 Output Error (lower=better)")
    ax.grid(alpha=0.3)

    # Panel 3: Perturbation amplification
    ax = axes[2]
    x_idx = range(len(names))
    w4_amp = [r["spec_amp_w4"] for r in stress_rows]
    ax.bar(x_idx, w4_amp, color=colors)
    ax.set_xticks(list(x_idx))
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=7)
    ax.set_title("W4A4 Spectral-Perturbation Amp.")
    ax.set_ylabel("||dY|| / ||dX|| (lower=better)")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig1_diagnostics.png", dpi=180)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running local diagnostics on {device}")
    grad_data = diag_dead_gradients()
    stress_rows = diag_12layer_stress_test(device)
    plot_diagnostics(grad_data, stress_rows)

    summary = {
        "device": str(device),
        "grad_coverage": {
            "naive_tau_nonzero_frac": grad_data["naive_tau_nonzero_frac"],
            "soft_tau_nonzero_frac": grad_data["soft_tau_nonzero_frac"],
            "naive_gam_nonzero_frac": grad_data["naive_gam_nonzero_frac"],
            "soft_gam_nonzero_frac": grad_data["soft_gam_nonzero_frac"],
        },
        "stress_test_12L": stress_rows,
    }
    (RESULTS_DIR / "diagnostics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
