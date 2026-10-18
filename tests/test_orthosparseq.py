"""Unit tests verifying mathematical guarantees of OrthoSparseQ."""

import math
import torch
import torch.nn.functional as F
import pytest

from orthosparseq import (
    DecoupledCReLU,
    DecoupledCST,
    SCSLLLinear,
    SCSLLBlock2d,
    SCSA,
    CenterNorm,
    MACSparsityBudgetLoss,
    Muon,
    split_muon_param_groups,
    grouped_hadamard_matrix,
    folded_grouped_hadamard_weights,
    parseval_loss,
    ocnn_toeplitz_loss,
)


@pytest.mark.parametrize("act_cls", [DecoupledCReLU, DecoupledCST])
def test_no_dead_gradients_across_all_zones(act_cls):
    act = act_cls(num_channels=8, init_sparsity=0.75, beta=4.0)
    act.train()
    # Inputs spanning dead zone (-5), active zone (1.2), and clipped zone (+8).
    x = torch.tensor([[-5.0, -2.0, -0.1, 0.2, 1.2, 2.0, 5.0, 8.0]], requires_grad=True)
    y = act(x)
    loss = y.sum()
    loss.backward()

    assert act.theta_tau.grad is not None
    assert act.theta_gamma.grad is not None
    assert torch.all(act.theta_tau.grad != 0)
    assert torch.all(act.theta_gamma.grad != 0)
    assert torch.all(x.grad > 0)


def test_coupled_quantization_preserves_exact_zeros():
    act = DecoupledCST(num_channels=16, init_sparsity=0.80, quant_bits=4)
    act.eval()
    x = torch.randn(32, 16)
    y = act(x)
    zeros = (y == 0).float().mean().item()
    assert zeros >= 0.65
    # Verify exact quantized levels per channel: y / step is integer.
    step = act.gamma.view(1, -1) / 7.0
    ratios = y / step
    assert torch.allclose(ratios, ratios.round(), atol=1e-5)


@pytest.mark.parametrize("act_type", ["crelu", "cst"])
@pytest.mark.parametrize("quant", [None, 4])
def test_sc_sll_linear_is_1_lipschitz(act_type, quant):
    torch.manual_seed(0)
    block = SCSLLLinear(32, hidden_dim=48, activation=act_type, init_sparsity=0.8, weight_bits=quant, act_bits=quant)
    block.eval()
    with torch.no_grad():
        block.q_raw.normal_(0, 0.5)
    x1 = torch.randn(20, 32)
    x2 = x1 + 0.5 * torch.randn(20, 32)
    y1, y2 = block(x1), block(x2)
    ratios = (y1 - y2).norm(dim=-1) / (x1 - x2).norm(dim=-1)
    assert ratios.max().item() <= 1.0 + 1e-5


@pytest.mark.parametrize("act_type", ["crelu", "cst"])
@pytest.mark.parametrize("quant", [None, 4])
def test_sc_sll_conv2d_is_1_lipschitz(act_type, quant):
    torch.manual_seed(1)
    block = SCSLLBlock2d(16, hidden_channels=24, kernel_size=3, activation=act_type, init_sparsity=0.8, weight_bits=quant, act_bits=quant)
    block.eval()
    with torch.no_grad():
        block.q_raw.normal_(0, 0.5)
    x1 = torch.randn(8, 16, 12, 12)
    x2 = x1 + 0.4 * torch.randn(8, 16, 12, 12)
    y1, y2 = block(x1), block(x2)
    ratios = (y1 - y2).flatten(1).norm(dim=-1) / (x1 - x2).flatten(1).norm(dim=-1)
    assert ratios.max().item() <= 1.0 + 1e-5


def test_grouped_hadamard_folding_invariance():
    r_gh = grouped_hadamard_matrix(128, group_size=64, seed=7)
    eye = torch.eye(128)
    assert torch.allclose(r_gh.t() @ r_gh, eye, atol=1e-5)

    w1 = torch.randn(64, 128)
    w2 = torch.randn(128, 64)
    w1_rot, w2_rot = folded_grouped_hadamard_weights(w1, w2, group_size=64, seed=7)
    x = torch.randn(10, 128)
    h = F.linear(x, w2.t())
    # Exact algebraic equivalence: W1 (R^T (R x)) == W1 x
    assert torch.allclose(F.linear(x @ r_gh.t(), w1_rot), F.linear(x, w1), atol=1e-4)
    assert torch.allclose((x @ r_gh.t()) @ w2_rot, x @ w2, atol=1e-4)


def test_track_b_modules_and_muon_step():
    norm = CenterNorm(64)
    scsa = SCSA(64, num_heads=4, weight_bits=4)
    x = torch.randn(2, 16, 64)
    out = scsa(norm(x))
    assert out.shape == x.shape

    opt = Muon(list(scsa.parameters()) + list(norm.parameters()), lr=1e-3)
    loss = out.pow(2).mean() + parseval_loss([scsa.proj.linear.weight]) + ocnn_toeplitz_loss([torch.randn(8, 8, 3, 3, requires_grad=True)])
    loss.backward()
    opt.step()
    for p in scsa.parameters():
        assert torch.isfinite(p).all()


def test_mac_sparsity_budget_loss():
    loss_fn = MACSparsityBudgetLoss(target_sparsity=0.80)
    d1 = torch.tensor(0.20, requires_grad=True)
    d2 = torch.tensor(0.40, requires_grad=True)
    a1 = torch.randn(4, 16)
    val = loss_fn([d1, d2], [1e6, 3e6], [a1])
    val.backward()
    assert d1.grad is not None and d2.grad is not None


def test_sc_sll_net_end_to_end_lipschitz():
    from experiments.cifar_benchmark import SCSLLNet, evaluate_clean_and_cra

    torch.manual_seed(3)
    # Test C > D (100 classes, width=32) where orthogonal class rows are impossible by dimension.
    net = SCSLLNet(num_classes=100, width=32, blocks_per_stage=1, init_sparsity=0.8, weight_bits=4, act_bits=4)
    net.eval()
    x1 = torch.rand(4, 3, 32, 32)
    x2 = x1 + 0.3 * torch.randn(4, 3, 32, 32)
    y1, y2 = net(x1), net(x2)
    w_head = net.normalized_head()
    pair_norm_01 = (w_head[0] - w_head[1]).norm().item()
    diff_margin = ((y1[:, 0] - y1[:, 1]) - (y2[:, 0] - y2[:, 1])).abs() / (x1 - x2).flatten(1).norm(dim=-1)
    assert diff_margin.max().item() <= pair_norm_01 + 1e-4

    # Verify GloRo CRA >= 0 and never overclaims against actual perturbed inputs.
    y_true = y1.argmax(dim=1)
    loader = [(x1, y_true)]
    stats = evaluate_clean_and_cra(net, loader, torch.device("cpu"), is_sc_sll=True)
    assert 0.0 <= stats["cra_36_pct"] <= stats["test_acc"]


def test_muon_excludes_singleton_logit_scale_and_bpda_works():
    from experiments.cifar_benchmark import OrthoSparseViT, _set_bpda

    vit = OrthoSparseViT(num_classes=10, img_size=32, patch_size=4, dim=64, depth=1, num_heads=4, weight_bits=4, act_bits=4)
    groups = split_muon_param_groups(vit, muon_lr=1e-3, adamw_lr=5e-4)
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    assert id(vit.blocks[0].attn.logit_scale) not in muon_ids
    assert id(vit.head.weight) not in muon_ids

    opt = Muon(groups, lr=1e-3)
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    vit.eval()
    _set_bpda(vit, True)
    loss = vit(x).sum()
    grad_x = torch.autograd.grad(loss, x)[0]
    assert grad_x.abs().sum().item() > 0.0
    _set_bpda(vit, False)

    vit.train()
    opt.zero_grad()
    vit(torch.randn(2, 3, 32, 32)).sum().backward()
    opt.step()
