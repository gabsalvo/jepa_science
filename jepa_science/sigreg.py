"""Sketched Isotropic Gaussian Regularization (SIGReg).

Clean-room implementation of the SIGReg loss from:

    Balestriero & LeCun, "LeJEPA: Provable and Scalable Self-Supervised
    Learning Without the Heuristics", arXiv:2511.08544 (2025).

SIGReg pushes a batch of embeddings ``z = f(x)`` toward a standard isotropic
Gaussian ``N(0, I_d)`` -- the distribution the paper proves minimizes worst-case
downstream risk (paper Sec. 3.1-3.2). It is the *only* anti-collapse term in
LeJEPA: no stop-gradient, no teacher/student, no whitening, no schedulers.

The mechanism (see SPEC.md for the full derivation):

1. Cramer-Wold (paper Lemma 3): ``Z =_d N(0, I_d)`` iff every 1-D projection
   ``a^T Z`` (over unit directions ``a``) is distributed ``N(0, 1)``. So we
   reduce a d-dimensional test to many cheap univariate tests.
2. Sketch: sample ``K`` directions uniformly on the sphere, project, and average
   a univariate normality test over the slices.
3. Per-slice test: Epps-Pulley (Epps & Pulley, 1983) -- the weighted L2 distance
   between the sample's empirical characteristic function and that of ``N(0, 1)``.

This module computes original code from those formulas; it does not reproduce the
reference repository's code (which ships under a NonCommercial license). See
NOTICE.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
from torch import Tensor

__all__ = ["sigreg_loss", "SIGReg", "epps_pulley_quadrature"]

Reduction = Literal["mean", "sum", "none"]


def epps_pulley_quadrature(
    n_knots: int = 17,
    t_max: float = 3.0,
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> tuple[Tensor, Tensor]:
    """Build the quadrature knots and weights for the Epps-Pulley integral.

    Paper Sec. 4 / Epps & Pulley (1983). The statistic is

        T = N * integral_{-inf}^{inf} |phi_hat(t) - phi(t)|^2 w(t) dt,

    with target CF ``phi(t) = exp(-t^2/2)`` (standard normal) and Gaussian window
    ``w(t) = exp(-t^2/2)``. The integrand is *even* in ``t``, so we integrate over
    ``[0, t_max]`` with the trapezoidal rule and double it (cheaper, same value).

    Returns:
        ``t``: knots, shape ``(n_knots,)``, including 0.
        ``weights``: combined weights ``trapezoid_i * w(t_i)``, shape ``(n_knots,)``.
            Folding ``w(t)`` into the weights lets ``forward`` skip recomputing it.
    """
    if n_knots < 2 or n_knots % 2 == 0:
        raise ValueError(f"n_knots must be an odd integer >= 3, got {n_knots}")
    if t_max <= 0:
        raise ValueError(f"t_max must be positive, got {t_max}")

    t = torch.linspace(0.0, t_max, n_knots, dtype=dtype, device=device)
    dt = t_max / (n_knots - 1)

    # Trapezoidal weights on [0, t_max] are (dt/2, dt, ..., dt, dt/2). The even
    # integrand means int_{-t_max}^{t_max} = 2 * int_0^{t_max}, so we double them:
    # interior -> 2*dt, endpoints -> dt.
    trapezoid = torch.full((n_knots,), 2.0 * dt, dtype=dtype, device=device)
    trapezoid[0] = dt
    trapezoid[-1] = dt

    window = torch.exp(-0.5 * t.square())  # w(t) = exp(-t^2/2), the Gaussian window
    weights = trapezoid * window
    return t, weights


def _sample_directions(
    dim: int,
    num_slices: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    generator: Optional[torch.Generator],
) -> Tensor:
    """Sample ``num_slices`` directions uniformly on the unit sphere S^{dim-1}.

    Paper Lemma 3 / Sec. 4: draw a ~ N(0, I_d) and L2-normalize -- a Gaussian is
    rotationally symmetric, so the normalized vector is uniform on the sphere.
    Resampled every call (``generator=None``) for stochastic coverage; pass a
    seeded ``generator`` to make a call reproducible (SPEC.md Sec. 6.6).
    """
    a = torch.randn(dim, num_slices, dtype=dtype, device=device, generator=generator)
    return a / a.norm(p=2, dim=0, keepdim=True)  # unit columns: each is a direction


def _slice_statistics(
    projections: Tensor, t: Tensor, weights: Tensor
) -> Tensor:
    """Per-slice Epps-Pulley statistic for already-projected samples.

    ``projections`` has shape ``(..., N, K)`` (N samples, K slices). Returns
    ``(..., K)``. Implements ``T_k = N * sum_i weights_i * |phi_hat(t_i) - phi(t_i)|^2``
    where ``phi(t) = exp(-t^2/2)`` is real, so the squared modulus splits into a
    cosine (real) and sine (imaginary) part.
    """
    n_samples = projections.shape[-2]
    # (..., N, K, n_knots): evaluate t * w for every sample, slice and knot.
    tw = projections.unsqueeze(-1) * t
    # Empirical CF components, averaged over the N samples (dim -3 after unsqueeze).
    cos_mean = tw.cos().mean(dim=-3)  # Re phi_hat(t) -> (..., K, n_knots)
    sin_mean = tw.sin().mean(dim=-3)  # Im phi_hat(t)
    phi = torch.exp(-0.5 * t.square())  # target CF of N(0,1), purely real
    # |phi_hat - phi|^2 = (Re - phi)^2 + Im^2. Cosine term penalizes wrong even
    # moments / variance; sine term penalizes asymmetry (e.g. nonzero mean).
    sq_err = (cos_mean - phi).square() + sin_mean.square()
    # Weighted quadrature over knots, scaled by N to form the test statistic.
    return torch.matmul(sq_err, weights) * n_samples


def sigreg_loss(
    embeddings: Tensor,
    num_slices: int = 1024,
    n_knots: int = 17,
    t_max: float = 3.0,
    *,
    reduction: Reduction = "mean",
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """SIGReg loss: distance of ``embeddings`` from a standard isotropic Gaussian.

    Sliced Epps-Pulley test toward ``N(0, I_d)`` (paper Sec. 4; SPEC.md Sec. 1-3).
    Minimized iff the embedding distribution has zero mean *and identity
    covariance* and is Gaussian along every direction -- which is exactly why it
    prevents collapse. NOTE: by design this does **not** center or whiten the
    embeddings internally (SPEC.md Sec. 6.5); doing so would mask collapse and
    defeat the mechanism, because then any full-rank covariance would pass.

    Args:
        embeddings: shape ``(..., N, d)`` -- ``N`` samples of dimension ``d``,
            with optional leading batch dimensions.
        num_slices: number of random 1-D projections ``K`` (paper default 1024).
            More slices reduce the variance of the sketch at linear cost.
        n_knots: odd number of quadrature knots for the CF integral (default 17).
        t_max: upper integration limit; the integrand is folded onto ``[0, t_max]``
            (default 3.0, matching the runnable reference; the paper text uses a
            wider domain -- see README fidelity notes).
        reduction: ``"mean"`` or ``"sum"`` over the ``K`` slices, or ``"none"`` to
            return the per-slice statistics of shape ``(..., K)``.
        generator: optional seeded RNG for reproducible projection directions.
            Leave ``None`` to resample fresh directions each call.

    Returns:
        Scalar loss for ``reduction in {"mean", "sum"}`` (per leading batch element
        if present), or ``(..., K)`` for ``"none"``.
    """
    if embeddings.dim() < 2:
        raise ValueError(
            f"embeddings must have shape (..., N, d); got {tuple(embeddings.shape)}"
        )
    dim = embeddings.shape[-1]
    t, weights = epps_pulley_quadrature(
        n_knots, t_max, dtype=embeddings.dtype, device=embeddings.device
    )
    directions = _sample_directions(
        dim,
        num_slices,
        dtype=embeddings.dtype,
        device=embeddings.device,
        generator=generator,
    )
    projections = torch.matmul(embeddings, directions)  # (..., N, K)
    stats = _slice_statistics(projections, t, weights)  # (..., K)

    if reduction == "mean":
        return stats.mean(dim=-1)
    if reduction == "sum":
        return stats.sum(dim=-1)
    if reduction == "none":
        return stats
    raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")


class SIGReg(torch.nn.Module):
    """``nn.Module`` wrapper around :func:`sigreg_loss`.

    Precomputes the quadrature knots/weights as buffers (so they move with
    ``.to(device)`` and are not rebuilt each step) and stores the configuration.
    See :func:`sigreg_loss` for the math and argument semantics.
    """

    t: Tensor
    weights: Tensor

    def __init__(
        self,
        num_slices: int = 1024,
        n_knots: int = 17,
        t_max: float = 3.0,
        *,
        reduction: Reduction = "mean",
    ) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.n_knots = n_knots
        self.t_max = t_max
        self.reduction: Reduction = reduction
        t, weights = epps_pulley_quadrature(n_knots, t_max)
        self.register_buffer("t", t)
        self.register_buffer("weights", weights)

    def forward(
        self, embeddings: Tensor, *, generator: Optional[torch.Generator] = None
    ) -> Tensor:
        # Reuse precomputed buffers (cast/moved to match the input) rather than
        # rebuilding the quadrature every step.
        t = self.t.to(dtype=embeddings.dtype, device=embeddings.device)
        weights = self.weights.to(dtype=embeddings.dtype, device=embeddings.device)
        directions = _sample_directions(
            embeddings.shape[-1],
            self.num_slices,
            dtype=embeddings.dtype,
            device=embeddings.device,
            generator=generator,
        )
        stats = _slice_statistics(torch.matmul(embeddings, directions), t, weights)
        if self.reduction == "mean":
            return stats.mean(dim=-1)
        if self.reduction == "sum":
            return stats.sum(dim=-1)
        if self.reduction == "none":
            return stats
        raise ValueError(f"invalid reduction {self.reduction!r}")

    def extra_repr(self) -> str:
        return (
            f"num_slices={self.num_slices}, n_knots={self.n_knots}, "
            f"t_max={self.t_max}, reduction={self.reduction!r}"
        )
