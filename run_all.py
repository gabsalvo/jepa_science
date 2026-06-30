#!/usr/bin/env python
"""One entry point to SEE the SIGReg / LeJEPA-lite results end to end.

It runs three things in order and tells you where the output lands:
  1. CORRECTNESS  -- reproduces the hand-verified golden value and the
                     isotropic-vs-collapsed gap, live.
  2. VISUAL       -- regenerates docs/not_collapse.png (SIGReg alone -> N(0,I)).
  3. TRAINING     -- trains LeJEPA-lite and saves the training-curve figure.

Usage:
    python run_all.py                 # auto: GPU if present, real CIFAR-10 run
    python run_all.py --quick         # fast CPU path on synthetic data, no download
    python run_all.py --epochs 40     # pick the training length
    python run_all.py --no-train      # just correctness + the not-collapse figure
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def banner(msg: str) -> None:
    print("\n" + "=" * 72 + f"\n  {msg}\n" + "=" * 72)


def correctness_snapshot() -> None:
    banner("1/3  CORRECTNESS (live)")
    from jepa_science import sigreg_loss

    # Reproduce the pinned, hand-verified golden (SPEC.md 6.2).
    g = torch.Generator().manual_seed(1234)
    z = torch.randn(4096, 16, dtype=torch.float64, generator=g)
    golden = sigreg_loss(z, num_slices=1024,
                         generator=torch.Generator().manual_seed(0)).item()
    print(f"  pinned golden SIGReg value : {golden:.8f}  (expected ~0.89415693)")
    assert abs(golden - 0.89415693) < 1e-4, "golden mismatch!"

    # Isotropic vs rank-1 collapsed: the loss must explode under collapse.
    iso = sigreg_loss(z, num_slices=1024,
                      generator=torch.Generator().manual_seed(7)).item()
    collapsed = z.clone()
    collapsed[:, 1:] = 0.0
    col = sigreg_loss(collapsed, num_slices=1024,
                      generator=torch.Generator().manual_seed(7)).item()
    print(f"  isotropic N(0,I)           : {iso:10.3f}")
    print(f"  rank-1 collapsed           : {col:10.3f}   ({col / iso:.0f}x larger)")
    print("  OK -- correctness reproduced.")


def make_figure() -> str | None:
    banner("2/3  VISUAL: SIGReg drives embeddings to an isotropic Gaussian")
    script = os.path.join(HERE, "docs", "make_figure.py")
    try:
        subprocess.run([sys.executable, script], check=True)
    except subprocess.CalledProcessError as e:  # pragma: no cover
        print(f"  figure step failed: {e}")
        return None
    return os.path.join(HERE, "docs", "not_collapse.png")


def run_training(quick: bool, epochs: int | None, device: str) -> str | None:
    banner("3/3  TRAINING: LeJEPA-lite")
    from torch.utils.data import DataLoader

    from lejepa_lite.train import (Config, MultiCropCIFAR10, SyntheticViews,
                                   save_plots, train)

    if quick:
        print("  --quick: 2 short epochs on synthetic data (CPU, no download).")
        from lejepa_lite.train import smoke_run
        hist = smoke_run(device="cpu")
        return save_plots(hist, os.path.join(HERE, "lejepa_lite_out"))

    cfg = Config(device=device, epochs=epochs or 40)
    print(f"  device={cfg.device}  epochs={cfg.epochs}  views={cfg.views}  "
          f"lambda={cfg.lamb}  slices={cfg.num_slices}")
    print("  (first run downloads CIFAR-10 to ./data ...)")
    loader = DataLoader(
        MultiCropCIFAR10(os.path.join(HERE, "data"), train=True, views=cfg.views),
        batch_size=cfg.batch_size, shuffle=True, drop_last=True,
        num_workers=2, persistent_workers=True,
    )
    t0 = time.time()
    hist = train(cfg, loader)
    print(f"  trained in {(time.time() - t0) / 60:.1f} min")
    return save_plots(hist, os.path.join(HERE, cfg.out_dir))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="fast CPU path, no download")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--no-train", action="store_true", help="skip the training step")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    print(f"torch {torch.__version__} | device {args.device} | "
          f"cuda {'available' if torch.cuda.is_available() else 'not available'}")

    outputs: list[str] = []
    correctness_snapshot()
    fig = make_figure()
    if fig:
        outputs.append(fig)
    if not args.no_train:
        trained = run_training(args.quick, args.epochs, args.device)
        if trained:
            outputs.append(trained)

    banner("DONE -- open these to see the results")
    for o in outputs:
        print(f"  {o}")


if __name__ == "__main__":
    main()
