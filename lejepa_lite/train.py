"""LeJEPA-lite: a minimal, heavily-commented LeJEPA trainer on CIFAR-10.

This is a teaching-oriented, single-file instantiation of LeJEPA
(Balestriero & LeCun, arXiv:2511.08544) built on the standalone ``jepa_science``
package. It deliberately mirrors the structure of the paper's ~50-line recipe:

    total embedding loss  =  lambda * SIGReg(views)  +  (1 - lambda) * prediction

with **no** stop-gradient, **no** teacher/student, **no** EMA, **no** schedulers
beyond a cosine LR. SIGReg (the isotropic-Gaussian regularizer) is the only thing
preventing representation collapse.

Differences from the authors' reference demo (intentional, see README "Fidelity
notes"): we use CIFAR-10 (torchvision built-in, Colab-free-tier friendly) instead
of Imagenette, and a small from-scratch CNN encoder instead of a ViT-small, so the
whole thing trains in minutes on a free GPU and has a CPU smoke path for CI.

Run:
    python -m lejepa_lite.train                 # full CIFAR-10 run (downloads data)
    python -m lejepa_lite.train --smoke         # tiny CPU smoke run, no download
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from jepa_science import SIGReg

# ---------------------------------------------------------------------------- #
# Config
# ---------------------------------------------------------------------------- #
@dataclass
class Config:
    # LeJEPA's single hyperparameter: trade-off between SIGReg and prediction.
    # The paper text recommends lambda = 0.05; the authors' runnable MINIMAL.md
    # uses 0.02. We default to the paper's headline value (see README fidelity notes).
    lamb: float = 0.05
    views: int = 4              # DINO-style multi-crop: number of augmented views V
    proj_dim: int = 64          # embedding dim fed to SIGReg (kept small on purpose)
    feat_dim: int = 256         # backbone feature dim (input to the probe)
    num_slices: int = 512       # SIGReg random projections (paper default 1024)
    batch_size: int = 256
    epochs: int = 100
    lr: float = 2e-3
    weight_decay: float = 5e-2
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    out_dir: str = "lejepa_lite_out"


# ---------------------------------------------------------------------------- #
# Model: small CNN encoder + MLP projector
# ---------------------------------------------------------------------------- #
def _conv_block(cin: int, cout: int) -> nn.Sequential:
    # Standard conv-bn-relu with a stride-2 downsample; nothing LeJEPA-specific.
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    """Tiny CIFAR CNN backbone + projector. ``f_theta`` in the paper's notation."""

    def __init__(self, feat_dim: int = 256, proj_dim: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            _conv_block(3, 64),    # 32 -> 16
            _conv_block(64, 128),  # 16 -> 8
            _conv_block(128, feat_dim),  # 8 -> 4
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        # Projection head: the SIGReg/prediction losses act on these embeddings,
        # while the online probe reads the pre-projection features (like the paper).
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, proj_dim),
        )

    def forward(self, views: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # views: (N, V, C, H, W). Flatten the view axis through the backbone.
        n, v = views.shape[:2]
        feats = self.backbone(views.flatten(0, 1))      # (N*V, feat_dim)
        proj = self.projector(feats)                    # (N*V, proj_dim)
        # Return features (for the probe) and projections reshaped to (V, N, d).
        return feats, proj.reshape(n, v, -1).transpose(0, 1)


# ---------------------------------------------------------------------------- #
# Data: DINO-style multi-crop CIFAR-10, plus a synthetic smoke dataset
# ---------------------------------------------------------------------------- #
class MultiCropCIFAR10(Dataset):
    """Returns ``V`` independently-augmented views of each CIFAR-10 image."""

    def __init__(self, root: str, train: bool, views: int) -> None:
        from torchvision import datasets, transforms  # local import: optional dep

        self.views = views
        self.ds = datasets.CIFAR10(root, train=train, download=True)
        # Multi-crop augmentation (the "prediction" task is to be invariant to these).
        self.aug = transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.3, 1.0), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
        ])

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        img, label = self.ds[i]
        views = torch.stack([self.aug(img) for _ in range(self.views)])
        return views, label


class SyntheticViews(Dataset):
    """Random tensors mimicking the multi-crop output shape; for the CPU smoke path.

    No download, no torchvision dataset -- lets CI exercise the full training step.
    """

    def __init__(self, n: int, views: int) -> None:
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, views, 3, 32, 32, generator=g)
        self.y = torch.randint(0, 10, (n,), generator=g)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int):
        return self.x[i], int(self.y[i])


# ---------------------------------------------------------------------------- #
# Losses and metrics
# ---------------------------------------------------------------------------- #
def prediction_loss(proj: torch.Tensor) -> torch.Tensor:
    """JEPA prediction / invariance term: views of one image should agree.

    proj is (V, N, d). Following the reference recipe, we use the mean view as the
    (implicit) prediction target and penalize each view's deviation from it -- a
    cheap, predictor-free instantiation of the JEPA predictive loss.
    """
    target = proj.mean(dim=0, keepdim=True)             # (1, N, d): consensus view
    return (proj - target).square().mean()


@torch.no_grad()
def isotropy_metrics(proj: torch.Tensor) -> dict[str, float]:
    """Diagnostics for "is the embedding distribution becoming isotropic Gaussian?".

    Returns the covariance eigenvalue spread (condition number; -> 1 when isotropic)
    and the mean absolute off-diagonal covariance (-> 0 when decorrelated).
    """
    z = proj.reshape(-1, proj.shape[-1])
    cov = torch.cov(z.T)
    eig = torch.linalg.eigvalsh(cov).clamp_min(1e-8)
    off_diag = cov - torch.diag(torch.diag(cov))
    return {
        "cond_number": (eig.max() / eig.min()).item(),
        "mean_abs_offdiag": off_diag.abs().mean().item(),
        "mean_var": torch.diag(cov).mean().item(),
    }


# ---------------------------------------------------------------------------- #
# Training
# ---------------------------------------------------------------------------- #
@dataclass
class History:
    sigreg: list[float] = field(default_factory=list)
    pred: list[float] = field(default_factory=list)
    cond_number: list[float] = field(default_factory=list)
    probe_acc: list[float] = field(default_factory=list)
    final_proj: Optional[torch.Tensor] = None


def train(cfg: Config, loader: DataLoader, steps_per_epoch: Optional[int] = None) -> History:
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)

    net = Encoder(cfg.feat_dim, cfg.proj_dim).to(device)
    probe = nn.Linear(cfg.feat_dim, 10).to(device)       # online linear probe (detached)
    sigreg = SIGReg(num_slices=cfg.num_slices).to(device)

    opt = torch.optim.AdamW(
        [{"params": net.parameters(), "weight_decay": cfg.weight_decay},
         {"params": probe.parameters(), "weight_decay": 0.0}],
        lr=cfg.lr,
    )
    total = cfg.epochs * (steps_per_epoch or len(loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total, 1))

    hist = History()
    net.train()
    for epoch in range(cfg.epochs):
        for step, (views, labels) in enumerate(loader):
            if steps_per_epoch is not None and step >= steps_per_epoch:
                break
            views, labels = views.to(device), labels.to(device)

            feats, proj = net(views)                     # feats: (N*V, f); proj: (V,N,d)
            # --- the LeJEPA objective ---------------------------------------- #
            sig = sigreg(proj.reshape(-1, cfg.proj_dim))  # SIGReg over all view-embeddings
            pred = prediction_loss(proj)                  # view-invariance
            lejepa = cfg.lamb * sig + (1.0 - cfg.lamb) * pred
            # --- online probe (does NOT affect the encoder; features detached) - #
            probe_logits = probe(feats.detach())
            probe_loss = F.cross_entropy(
                probe_logits, labels.repeat_interleave(cfg.views)
            )
            loss = lejepa + probe_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        # --- per-epoch logging ---------------------------------------------- #
        m = isotropy_metrics(proj.detach())
        with torch.no_grad():
            acc = (probe_logits.argmax(1) == labels.repeat_interleave(cfg.views)).float().mean()
        hist.sigreg.append(sig.item())
        hist.pred.append(pred.item())
        hist.cond_number.append(m["cond_number"])
        hist.probe_acc.append(acc.item())
        print(
            f"epoch {epoch:3d} | sigreg {sig.item():8.4f} | pred {pred.item():7.4f} "
            f"| cov cond# {m['cond_number']:8.2f} | probe acc {acc.item():.3f}"
        )
    hist.final_proj = proj.detach().reshape(-1, cfg.proj_dim).cpu()
    return hist


def save_plots(hist: History, out_dir: str) -> Optional[str]:
    """Save the "watch it not collapse" figure: losses, isotropy, Gaussianization."""
    try:
        import os
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots (pip install 'jepa-science[demo]').")
        return None

    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(hist.sigreg, label="SIGReg")
    ax[0].plot(hist.pred, label="prediction")
    ax[0].set(title="Losses", xlabel="epoch"); ax[0].legend(); ax[0].set_yscale("log")
    # Condition number -> 1 means the covariance has become isotropic.
    ax[1].plot(hist.cond_number)
    ax[1].axhline(1.0, ls="--", c="gray")
    ax[1].set(title="Embedding covariance condition number\n(-> 1 = isotropic)",
              xlabel="epoch", yscale="log")
    # A 1-D random projection of the final embeddings vs. the N(0,1) target density.
    if hist.final_proj is not None:
        d = hist.final_proj.shape[1]
        a = torch.randn(d); a /= a.norm()
        s = (hist.final_proj @ a).numpy()
        ax[2].hist(s, bins=60, density=True, alpha=0.7, label="projected embeddings")
        xs = torch.linspace(-4, 4, 200)
        ax[2].plot(xs, (1 / math.sqrt(2 * math.pi)) * torch.exp(-xs**2 / 2),
                   "r", label="N(0,1)")
        ax[2].set(title="1-D projection vs target"); ax[2].legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "lejepa_isotropy.png")
    fig.savefig(path, dpi=110)
    print(f"saved {path}")
    return path


def smoke_run(device: str = "cpu") -> History:
    """A few CPU training steps on synthetic data -- used by CI / pytest."""
    cfg = Config(
        device=device, epochs=2, batch_size=16, views=2, proj_dim=16,
        num_slices=64, feat_dim=64,
    )
    loader = DataLoader(SyntheticViews(n=64, views=cfg.views),
                        batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    return train(cfg, loader, steps_per_epoch=2)


def main() -> None:
    p = argparse.ArgumentParser(description="LeJEPA-lite on CIFAR-10")
    p.add_argument("--smoke", action="store_true", help="tiny CPU run, no download")
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--lamb", type=float, default=Config.lamb)
    p.add_argument("--views", type=int, default=Config.views)
    p.add_argument("--device", type=str, default=Config.device)
    p.add_argument("--data-root", type=str, default="data")
    args = p.parse_args()

    if args.smoke:
        smoke_run(device=args.device)
        print("smoke run OK")
        return

    cfg = Config(epochs=args.epochs, lamb=args.lamb, views=args.views, device=args.device)
    loader = DataLoader(
        MultiCropCIFAR10(args.data_root, train=True, views=cfg.views),
        batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=4,
    )
    hist = train(cfg, loader)
    save_plots(hist, cfg.out_dir)


if __name__ == "__main__":
    main()
