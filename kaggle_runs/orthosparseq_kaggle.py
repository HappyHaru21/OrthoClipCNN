"""Kaggle 2xT4 runner: Track A (SC-SLL CIFAR-10/100) + Track B (224x224 Imagenette Ablation + ViT-GH)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

KAGGLE_SRC = Path("/kaggle/input/orthosparseq-code")
if KAGGLE_SRC.exists():
    sys.path.insert(0, str(KAGGLE_SRC))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.cifar_benchmark import train_and_eval


def _cfg(model, dataset, epochs=40, batch_size=128, width=64, lr=1e-3, wbits=None, abits=None):
    return SimpleNamespace(
        model=model,
        dataset=dataset,
        epochs=epochs,
        batch_size=batch_size,
        width=width,
        lr=lr,
        target_sparsity=0.78,
        wbits=wbits,
        abits=abits,
        data_dir="./data",
        out="",
    )


def main():
    runs = [
        # --- Track A: Certified 1-Lipschitz (standard CRA@36/255 benchmark) ---
        _cfg("sc_sll", "cifar10", epochs=50, width=96),
        _cfg("sc_sll", "cifar10", epochs=50, width=96, wbits=4, abits=4),
        _cfg("sc_sll", "cifar100", epochs=50, width=96, wbits=4, abits=4),
        # --- Track B: 224x224 Imagenette Single-Factor Ablation Chain + ViT-GH ---
        _cfg("resnet_std", "imagenette", epochs=35, batch_size=64, width=64),
        _cfg("resnet_centernorm", "imagenette", epochs=35, batch_size=64, width=64),
        _cfg("resnet_cst", "imagenette", epochs=35, batch_size=64, width=64),
        _cfg("resnet_muon", "imagenette", epochs=35, batch_size=64, width=64),
        _cfg("resnet_full", "imagenette", epochs=35, batch_size=64, width=64),
        _cfg("resnet_full", "imagenette", epochs=35, batch_size=64, width=64, wbits=4, abits=4),
        _cfg("vit_full", "imagenette", epochs=40, batch_size=64, width=192),
        _cfg("vit_full", "imagenette", epochs=40, batch_size=64, width=192, wbits=4, abits=4),
    ]

    results = []
    for cfg in runs:
        print(f"\n=== Running {cfg.model} | {cfg.dataset} | W{cfg.wbits or 32}A{cfg.abits or 32} ===")
        res = train_and_eval(cfg)
        results.append(res)
        print(json.dumps(res, indent=2))
        Path("results_kaggle.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
