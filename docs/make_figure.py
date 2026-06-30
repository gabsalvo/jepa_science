"""Generate docs/not_collapse.png: a self-contained demonstration that minimizing
SIGReg alone turns an anisotropic, partially-collapsed batch into N(0, I).

This isolates the SIGReg primitive (no encoder, no data download) so the figure is
fully reproducible: `python docs/make_figure.py`. It is NOT a CIFAR benchmark.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from jepa_science import SIGReg

torch.manual_seed(0)
D = 8
# Anisotropic init with a near-collapsed dimension (variance ~0.04).
scales = torch.tensor([1.7, 0.2, 1.4, 0.5, 0.2, 1.0, 0.6, 1.5])
z = torch.nn.Parameter(torch.randn(2048, D) @ torch.diag(scales))
init = z.detach().clone()

opt = torch.optim.Adam([z], lr=0.03)
crit = SIGReg(num_slices=256)
gen = torch.Generator().manual_seed(7)

loss_hist, cond_hist, minvar_hist = [], [], []
for _ in range(400):
    opt.zero_grad()
    loss = crit(z, generator=gen)
    loss.backward()
    opt.step()
    with torch.no_grad():
        cov = torch.cov(z.T)
        eig = torch.linalg.eigvalsh(cov).clamp_min(1e-8)
        loss_hist.append(loss.item())
        cond_hist.append((eig.max() / eig.min()).item())
        minvar_hist.append(torch.diag(cov).min().item())

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(loss_hist)
ax[0].set(title="SIGReg loss", xlabel="step", yscale="log")
ax[1].plot(cond_hist, label="cov condition #")
ax[1].plot(minvar_hist, label="smallest variance")
ax[1].axhline(1.0, ls="--", c="gray")
ax[1].set(title="Covariance → identity\n(cond# → 1, no dim collapses to 0)",
          xlabel="step", yscale="log")
ax[1].legend()

# Before/after 1-D random projection vs the N(0,1) target.
a = torch.randn(D); a /= a.norm()
xs = torch.linspace(-4, 4, 200)
pdf = (1 / math.sqrt(2 * math.pi)) * torch.exp(-xs**2 / 2)
ax[2].hist((init @ a).numpy(), bins=60, density=True, alpha=0.5, label="before")
ax[2].hist((z.detach() @ a).numpy(), bins=60, density=True, alpha=0.6, label="after")
ax[2].plot(xs, pdf, "r", label="N(0,1)")
ax[2].set(title="1-D projection of embeddings"); ax[2].legend()

fig.tight_layout()
os.makedirs(os.path.dirname(__file__) or ".", exist_ok=True)
out = os.path.join(os.path.dirname(__file__), "not_collapse.png")
fig.savefig(out, dpi=110)
print("cond#  %.1f -> %.2f" % (cond_hist[0], cond_hist[-1]))
print("min var %.4f -> %.2f" % (minvar_hist[0], minvar_hist[-1]))
print("saved", out)
