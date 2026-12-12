"""OrthoSparseQ Track A (SC-SLL 1-Lipschitz) & Track B (Ablated ResNet + 224x224 ViT-GH) benchmark suite."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

from orthosparseq import (
    CenterNorm,
    CoupledDeadZoneQuantizer,
    DecoupledConv2d,
    DecoupledCST,
    DecoupledLinear,
    MACSparsityBudgetLoss,
    Muon,
    SCSA,
    SCSLLBlock2d,
    SCSLLLinear,
    grouped_hadamard_matrix,
    ocnn_toeplitz_loss,
    parseval_loss,
    split_muon_param_groups,
)
from orthosparseq.activations import _BaseDecoupledActivation


class OldOrthoClipCNN(nn.Module):
    """Original 2-layer prototype evaluated cleanly on testset."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        nn.init.orthogonal_(self.conv1.weight)
        self.tau1 = nn.Parameter(torch.ones(32))
        self.clip1 = nn.Parameter(torch.ones(32) * 3.0)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 16 * 16, num_classes)
        nn.init.orthogonal_(self.fc1.weight)
        self._last_sparsity = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv1(x)
        h = torch.clamp(F.relu(z - self.tau1.view(1, -1, 1, 1)), max=self.clip1.view(1, -1, 1, 1))
        self._last_sparsity = (h == 0).float().mean().item()
        return self.fc1(self.pool(h).flatten(1))


class SCSLLNet(nn.Module):
    """Track A: Provably 1-Lipschitz network on raw [0, 1] images with exact GloRo-style CRA."""

    def __init__(
        self,
        num_classes: int = 10,
        width: int = 64,
        blocks_per_stage: int = 2,
        init_sparsity: float = 0.78,
        weight_bits: int | None = None,
        act_bits: int | None = None,
    ) -> None:
        super().__init__()
        self.stem_w = nn.Parameter(torch.empty(width, 3))
        nn.init.orthogonal_(self.stem_w)
        self.w_quant = (
            CoupledDeadZoneQuantizer(bits=weight_bits, per_channel=True, ch_axis=0)
            if weight_bits is not None
            else None
        )
        self.stage1 = nn.ModuleList(
            [
                SCSLLBlock2d(width, width, 3, "cst", init_sparsity, weight_bits, act_bits)
                for _ in range(blocks_per_stage)
            ]
        )
        self.stage2 = nn.ModuleList(
            [
                SCSLLBlock2d(width, width, 3, "cst", init_sparsity, weight_bits, act_bits)
                for _ in range(blocks_per_stage)
            ]
        )
        self.fc_block = SCSLLLinear(width, width, "cst", init_sparsity, weight_bits, act_bits)
        self.head = nn.Parameter(torch.empty(num_classes, width))
        nn.init.orthogonal_(self.head)

    def normalized_stem(self) -> torch.Tensor:
        w_s = self.w_quant(self.stem_w) if self.w_quant is not None else self.stem_w
        # Enforce ||stem||_2 <= 1.0 in forward so feature extractor is strictly 1-Lipschitz.
        sn = torch.linalg.matrix_norm(w_s, ord=2).clamp(min=1.0)
        return w_s / sn

    def normalized_head(self) -> torch.Tensor:
        return F.normalize(self.head, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_s = self.normalized_stem()
        # Center raw [0,1] inputs by constant 0.5 (1-Lipschitz shift).
        h = F.conv2d(x - 0.5, w_s.view(w_s.shape[0], w_s.shape[1], 1, 1))
        for blk in self.stage1:
            h = blk(h)
        h = 2.0 * F.avg_pool2d(h, 2)
        for blk in self.stage2:
            h = blk(h)
        h = h.mean(dim=(2, 3)) * math.sqrt(h.shape[2] * h.shape[3])
        h = self.fc_block(h)
        return F.linear(h, self.normalized_head())

    def collect_sparsity_stats(self) -> tuple[list[torch.Tensor], list[float], list[torch.Tensor], float]:
        acts = [b.act for b in [*self.stage1, *self.stage2, self.fc_block]]
        soft_d = [a.last_soft_density for a in acts if a.last_soft_density is not None]
        macs = [1.0] * len(soft_d)
        avg_sp = 100.0 * (1.0 - sum(float(a.last_density.item()) for a in acts) / len(acts))
        return soft_d, macs, [], avg_sp


class _ResBlock(nn.Module):
    """Configurable residual block supporting single-factor ablations."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        stride: int = 1,
        use_center_norm: bool = True,
        use_cst: bool = True,
        init_sparsity: float = 0.78,
        weight_bits: int | None = None,
        act_bits: int | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = DecoupledConv2d(in_c, out_c, 3, stride=stride, weight_bits=weight_bits)
        self.conv2 = DecoupledConv2d(out_c, out_c, 3, stride=1, weight_bits=weight_bits)
        self.norm1 = (
            CenterNorm(out_c, channel_first=True) if use_center_norm else nn.BatchNorm2d(out_c)
        )
        self.norm2 = (
            CenterNorm(out_c, channel_first=True) if use_center_norm else nn.BatchNorm2d(out_c)
        )
        self.act1 = (
            DecoupledCST(out_c, init_sparsity=init_sparsity, quant_bits=act_bits)
            if use_cst
            else nn.ReLU()
        )
        self.act2 = (
            DecoupledCST(out_c, init_sparsity=init_sparsity, quant_bits=act_bits)
            if use_cst
            else nn.ReLU()
        )
        self.shortcut = (
            DecoupledConv2d(in_c, out_c, 1, stride=stride, padding=0, weight_bits=weight_bits)
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )
        self.alpha = nn.Parameter(torch.tensor(0.5)) if use_center_norm else 1.0
        self.last_acts: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a1 = self.act1(self.norm1(self.conv1(x)))
        a2 = self.act2(self.norm2(self.conv2(a1)))
        self.last_acts = [a1, a2]
        return self.shortcut(x) + self.alpha * a2


class TrackBResNet(nn.Module):
    """Track B ResNet supporting full single-factor ablation chain."""

    def __init__(
        self,
        num_classes: int = 10,
        width: int = 64,
        use_center_norm: bool = True,
        use_cst: bool = True,
        init_sparsity: float = 0.78,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        large_input: bool = False,
    ) -> None:
        super().__init__()
        stem_stride = 2 if large_input else 1
        self.stem = DecoupledConv2d(3, width, 7 if large_input else 3, stride=stem_stride, weight_bits=weight_bits)
        self.pool0 = nn.MaxPool2d(3, stride=2, padding=1) if large_input else nn.Identity()
        self.norm0 = CenterNorm(width, channel_first=True) if use_center_norm else nn.BatchNorm2d(width)
        self.act0 = DecoupledCST(width, init_sparsity=init_sparsity, quant_bits=act_bits) if use_cst else nn.ReLU()
        self.blocks = nn.ModuleList(
            [
                _ResBlock(width, width, 1, use_center_norm, use_cst, init_sparsity, weight_bits, act_bits),
                _ResBlock(width, width * 2, 2, use_center_norm, use_cst, init_sparsity, weight_bits, act_bits),
                _ResBlock(width * 2, width * 4, 2, use_center_norm, use_cst, init_sparsity, weight_bits, act_bits),
            ]
        )
        self.head = nn.Linear(width * 4, num_classes)
        self._last_relu_sparsity = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act0(self.norm0(self.pool0(self.stem(x))))
        acts = [h]
        for blk in self.blocks:
            h = blk(h)
            acts.extend(blk.last_acts)
        self._last_acts = acts
        with torch.no_grad():
            self._last_relu_sparsity = 100.0 * sum((a == 0).float().mean().item() for a in acts) / len(acts)
        return self.head(h.mean(dim=(2, 3)))


class _ViTBlock(nn.Module):
    """ViT block with SCSA, CenterNorm, Folded-GH (G=64) on dense fc1 input, and unrotated DecoupledCST."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        mlp_ratio: int = 4,
        init_sparsity: float = 0.78,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        use_gh: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = CenterNorm(dim)
        self.attn = SCSA(dim, num_heads=num_heads, weight_bits=weight_bits)
        self.norm2 = CenterNorm(dim)
        self.fc1 = DecoupledLinear(dim, dim * mlp_ratio, weight_bits=weight_bits)
        self.act = DecoupledCST(dim * mlp_ratio, init_sparsity=init_sparsity, quant_bits=act_bits)
        self.fc2 = DecoupledLinear(dim * mlp_ratio, dim, weight_bits=weight_bits)
        self.alpha1 = nn.Parameter(torch.tensor(0.5))
        self.alpha2 = nn.Parameter(torch.tensor(0.5))
        if use_gh and dim % 64 == 0:
            self.register_buffer("r_gh", grouped_hadamard_matrix(dim, group_size=64, seed=17))
        else:
            self.r_gh = None
        self.last_hidden: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.alpha1 * self.attn(self.norm1(x))
        xn = self.norm2(x)
        if self.r_gh is not None:
            # Simulates pre-linear folded R_GH: (x R^T) (W1 R^T)^T = x W1^T with outlier-smoothed dense stream.
            xn = xn @ self.r_gh.t()
        h = self.act(self.fc1(xn))
        self.last_hidden = h
        return x + self.alpha2 * self.fc2(h)


class OrthoSparseViT(nn.Module):
    """Track B ViT testing SCSA + Folded Grouped Hadamard (G=64) + DecoupledCST at 224x224 or 32x32."""

    def __init__(
        self,
        num_classes: int = 10,
        img_size: int = 224,
        patch_size: int = 16,
        dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        init_sparsity: float = 0.78,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        use_gh: bool = True,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [_ViTBlock(dim, num_heads, 4, init_sparsity, weight_bits, act_bits, use_gh) for _ in range(depth)]
        )
        self.norm = CenterNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self._last_acts: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        acts = []
        for blk in self.blocks:
            h = blk(h)
            if blk.last_hidden is not None:
                acts.append(blk.last_hidden)
        self._last_acts = acts
        return self.head(self.norm(h).mean(dim=1))


def get_loaders(dataset: str, batch_size: int, data_dir: str, raw_pixels: bool = False):
    if dataset == "imagenette":
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        train_tf = T.Compose(
            [T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor()]
            + ([] if raw_pixels else [T.Normalize(mean, std)])
        )
        test_tf = T.Compose(
            [T.Resize(256), T.CenterCrop(224), T.ToTensor()]
            + ([] if raw_pixels else [T.Normalize(mean, std)])
        )
        trainset = torchvision.datasets.Imagenette(root=data_dir, split="train", size="320px", download=True, transform=train_tf)
        testset = torchvision.datasets.Imagenette(root=data_dir, split="val", size="320px", download=True, transform=test_tf)
        return (
            torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True),
            torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True),
            10,
            224,
        )

    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    train_tf = T.Compose(
        [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()]
        + ([] if raw_pixels else [T.Normalize(mean, std)])
    )
    test_tf = T.Compose([T.ToTensor()] + ([] if raw_pixels else [T.Normalize(mean, std)]))
    cls = torchvision.datasets.CIFAR100 if dataset == "cifar100" else torchvision.datasets.CIFAR10
    trainset = cls(root=data_dir, train=True, download=True, transform=train_tf)
    testset = cls(root=data_dir, train=False, download=True, transform=test_tf)
    return (
        torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True),
        torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True),
        100 if dataset == "cifar100" else 10,
        32,
    )


@torch.no_grad()
def evaluate_clean_and_cra(model: nn.Module, loader, device: torch.device, is_sc_sll: bool = False):
    model.eval()
    correct, total, cra36, cra72 = 0, 0, 0, 0
    w_head = model.normalized_head() if is_sc_sll else None
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        if is_sc_sll and w_head is not None:
            # Exact GloRo-style per-example certificate: min_{j != y} (z_y - z_j) / ||w_y - w_j||_2
            # Because feature extractor has L_feat <= 1.0 and inputs are raw [0, 1] pixels, radii are exact in L2 pixel units.
            w_y = w_head[y]  # (B, D)
            diffs = w_y.unsqueeze(1) - w_head.unsqueeze(0)  # (B, C, D)
            pair_norms = diffs.norm(dim=-1).clamp(min=1e-8)  # (B, C)
            z_y = logits.gather(1, y.unsqueeze(1))  # (B, 1)
            margins = (z_y - logits) / pair_norms
            mask = F.one_hot(y, logits.shape[1]).bool()
            radii = margins.masked_fill(mask, float("inf")).min(dim=1).values
            cra36 += ((preds == y) & (radii >= 36.0 / 255.0)).sum().item()
            cra72 += ((preds == y) & (radii >= 72.0 / 255.0)).sum().item()

    out = {"test_acc": round(100.0 * correct / total, 2)}
    if is_sc_sll:
        out["cra_36_pct"] = round(100.0 * cra36 / total, 2)
        out["cra_72_pct"] = round(100.0 * cra72 / total, 2)
    return out


def _set_bpda(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, _BaseDecoupledActivation):
            m.set_bpda(enabled)


def bpda_pgd_eval(
    model: nn.Module,
    loader,
    device: torch.device,
    norm: str = "linf",
    eps: float = 8.0 / 255.0,
    steps: int = 20,
    restarts: int = 2,
    raw_pixels: bool = False,
    max_batches: int | None = None,
) -> float:
    """Multi-restart BPDA-PGD using smooth Softplus-STE in backward and hard sparse forward."""
    model.eval()
    # In normalized coordinates, scale eps conservatively by 1 / min_std.
    eps_eff = eps if raw_pixels else (eps / 0.229)
    step_sz = eps_eff / 4.0
    correct_all, total = 0, 0

    for b_idx, (x, y) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        worst_correct = torch.ones(y.size(0), dtype=torch.bool, device=device)

        _set_bpda(model, True)
        for _ in range(restarts):
            if norm == "linf":
                delta = torch.empty_like(x).uniform_(-eps_eff, eps_eff)
            else:
                d = torch.randn_like(x).flatten(1)
                d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-8)
                delta = (d * eps_eff * torch.rand(x.size(0), 1, device=device)).view_as(x)
            x_adv = (x + delta).detach()

            for _ in range(steps):
                x_adv.requires_grad_(True)
                loss = F.cross_entropy(model(x_adv), y)
                grad = torch.autograd.grad(loss, x_adv)[0]
                with torch.no_grad():
                    if norm == "linf":
                        x_adv = x_adv + step_sz * grad.sign()
                        x_adv = x + (x_adv - x).clamp(-eps_eff, eps_eff)
                    else:
                        g_flat = grad.flatten(1)
                        g_dir = g_flat / g_flat.norm(dim=1, keepdim=True).clamp(min=1e-8)
                        x_adv = x_adv + step_sz * g_dir.view_as(x)
                        d_flat = (x_adv - x).flatten(1)
                        d_norm = d_flat.norm(dim=1, keepdim=True).clamp(min=1e-8)
                        scale = (eps_eff / d_norm).clamp(max=1.0)
                        x_adv = x + (d_flat * scale).view_as(x)
                    if raw_pixels:
                        x_adv = x_adv.clamp(0.0, 1.0)

            _set_bpda(model, False)
            with torch.no_grad():
                worst_correct &= (model(x_adv).argmax(dim=1) == y)
            _set_bpda(model, True)

        _set_bpda(model, False)
        correct_all += worst_correct.sum().item()
        total += y.size(0)

    return round(100.0 * correct_all / max(total, 1), 2)


def train_and_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_pixels = args.model == "sc_sll"
    train_loader, test_loader, num_classes, img_size = get_loaders(
        args.dataset, args.batch_size, args.data_dir, raw_pixels=raw_pixels
    )
    budget_loss = MACSparsityBudgetLoss(
        target_sparsity=args.target_sparsity, lambda_budget=2.0, lambda_hoyer=1e-3
    )

    use_muon = args.model in ("resnet_muon", "resnet_full", "vit_full")
    use_ocnn = args.model in ("resnet_ocnn", "resnet_full")
    use_center_norm = args.model in ("resnet_centernorm", "resnet_cst", "resnet_muon", "resnet_ocnn", "resnet_full", "vit_full")
    use_cst = args.model in ("resnet_cst", "resnet_muon", "resnet_ocnn", "resnet_full", "vit_full")

    if args.model == "old":
        model = OldOrthoClipCNN(num_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    elif args.model == "sc_sll":
        model = SCSLLNet(
            num_classes, width=args.width, blocks_per_stage=2,
            init_sparsity=args.target_sparsity, weight_bits=args.wbits, act_bits=args.abits
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    elif args.model == "vit_full":
        model = OrthoSparseViT(
            num_classes, img_size=img_size, patch_size=16 if img_size == 224 else 4,
            dim=192, depth=6, num_heads=6, init_sparsity=args.target_sparsity,
            weight_bits=args.wbits, act_bits=args.abits, use_gh=True,
        ).to(device)
        opt = Muon(split_muon_param_groups(model, muon_lr=args.lr, adamw_lr=args.lr), lr=args.lr, weight_decay=1e-4)
    else:
        model = TrackBResNet(
            num_classes, width=args.width, use_center_norm=use_center_norm, use_cst=use_cst,
            init_sparsity=args.target_sparsity, weight_bits=args.wbits, act_bits=args.abits,
            large_input=(img_size == 224),
        ).to(device)
        if use_muon:
            opt = Muon(split_muon_param_groups(model, muon_lr=args.lr, adamw_lr=args.lr), lr=args.lr, weight_decay=1e-4)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        beta = 2.0 + (16.0 - 2.0) * (epoch / max(args.epochs - 1, 1))
        for m in model.modules():
            if hasattr(m, "set_beta"):
                m.set_beta(beta)

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits * (4.0 if args.model == "sc_sll" else 1.0), y)

            if args.model == "sc_sll":
                sd, macs, acts_out, _ = model.collect_sparsity_stats()
                if sd:
                    loss = loss + budget_loss(sd, macs, acts_out)
            elif use_cst:
                cst_mods = [m for m in model.modules() if isinstance(m, DecoupledCST)]
                sd = [a.last_soft_density for a in cst_mods if a.last_soft_density is not None]
                acts_out = getattr(model, "_last_acts", [])
                if sd:
                    loss = loss + budget_loss(sd, [1.0] * len(sd), acts_out if acts_out else None)

            if use_ocnn:
                convs = [m.conv.weight for m in model.modules() if isinstance(m, DecoupledConv2d) and m.conv.weight.shape[-1] == 3]
                if convs:
                    loss = loss + 1e-4 * ocnn_toeplitz_loss(convs, c_max=1.5) + 1e-4 * parseval_loss(convs, c_max=1.5)

            loss.backward()
            opt.step()
        sched.step()

    res = evaluate_clean_and_cra(model, test_loader, device, is_sc_sll=(args.model == "sc_sll"))
    if args.model == "old":
        res["act_sparsity_pct"] = round(model._last_sparsity * 100.0, 2)
    elif args.model == "sc_sll":
        _, _, _, sp = model.collect_sparsity_stats()
        res["act_sparsity_pct"] = round(sp, 2)
        res["bpda_pgd_l2_36"] = bpda_pgd_eval(model, test_loader, device, norm="l2", eps=36.0 / 255.0, steps=20, restarts=2, raw_pixels=True)
    elif use_cst:
        cst_mods = [m for m in model.modules() if isinstance(m, DecoupledCST)]
        res["act_sparsity_pct"] = round(100.0 * (1.0 - sum(float(a.last_density.item()) for a in cst_mods) / len(cst_mods)), 2)
        res["bpda_pgd_linf_4"] = bpda_pgd_eval(model, test_loader, device, norm="linf", eps=4.0 / 255.0, steps=20, restarts=2, raw_pixels=False)
    else:
        res["act_sparsity_pct"] = round(getattr(model, "_last_relu_sparsity", 0.0), 2)
        res["bpda_pgd_linf_4"] = bpda_pgd_eval(model, test_loader, device, norm="linf", eps=4.0 / 255.0, steps=20, restarts=2, raw_pixels=False)

    res["elapsed_s"] = round(time.time() - t0, 1)
    res["config"] = vars(args)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        choices=["old", "sc_sll", "resnet_std", "resnet_centernorm", "resnet_cst", "resnet_muon", "resnet_ocnn", "resnet_full", "vit_full"],
        default="resnet_full",
    )
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "imagenette"], default="imagenette")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--target-sparsity", type=float, default=0.78)
    p.add_argument("--wbits", type=int, default=None)
    p.add_argument("--abits", type=int, default=None)
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    res = train_and_eval(args)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
