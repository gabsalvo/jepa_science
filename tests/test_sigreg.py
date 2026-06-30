"""Test suite for the SIGReg primitive.

Coverage:
  * correctness vs an independent numpy oracle (the linchpin, SPEC.md Sec. 6.2),
  * threshold/ordering properties matching the reference repo's tests,
  * collapse avoidance on a toy tensor (the headline "it doesn't collapse"),
  * the Theorem 4 gradient bound, verified numerically,
  * a pinned golden value, shapes/reductions, and input validation.

All tests are CPU-only and deterministic.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from jepa_science import SIGReg, epps_pulley_quadrature, sigreg_loss
from jepa_science.sigreg import _slice_statistics

from ._oracle import epps_pulley_oracle


# --------------------------------------------------------------------------- #
# Correctness: package == independent numpy oracle (RNG-independent).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_knots,t_max", [(17, 3.0), (33, 5.0), (9, 3.0)])
def test_matches_numpy_oracle(n_knots, t_max):
    """The per-slice statistic must equal the independent numpy implementation."""
    torch.manual_seed(0)
    projections = torch.randn(2000, 7, dtype=torch.float64)  # 2000 samples, 7 slices
    t, weights = epps_pulley_quadrature(n_knots, t_max, dtype=torch.float64)
    got = _slice_statistics(projections, t, weights).numpy()
    expected = epps_pulley_oracle(projections.numpy(), n_knots, t_max)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


def test_knot_zero_contributes_nothing():
    """At t=0 the empirical and target CFs both equal 1, so its weight is moot."""
    torch.manual_seed(1)
    x = torch.randn(500, 1, dtype=torch.float64)
    t, weights = epps_pulley_quadrature(17, 3.0, dtype=torch.float64)
    # Zeroing the t=0 weight changes nothing (sq_err is 0 there).
    w2 = weights.clone()
    w2[0] = 0.0
    assert torch.allclose(
        _slice_statistics(x, t, weights), _slice_statistics(x, t, w2), atol=1e-12
    )


# --------------------------------------------------------------------------- #
# Threshold / ordering: mirrors the reference repo's assertions.
# --------------------------------------------------------------------------- #
def test_standard_normal_low_statistic_and_separation():
    """N(0,1) marginals score O(1); non-Gaussian scores far higher (strong power).

    The reference test asserts ``< 1.0`` per column, but under H0 the EP statistic
    converges in distribution (it does not shrink with N), so its mean is an O(1)
    constant (~1.0 here) and an individual column can exceed 1.0 by chance. The
    robust, RNG-stable claim is *separation*: uniform data scores ~80x higher.
    """
    torch.manual_seed(42)
    t, weights = epps_pulley_quadrature()
    normal = _slice_statistics(torch.randn(1000, 64), t, weights).mean()
    uniform = _slice_statistics(torch.rand(1000, 64) * 2 - 1, t, weights).mean()
    assert normal < 2.0, normal                 # Gaussian marginals -> small, O(1)
    assert uniform > 30 * normal, (normal, uniform)  # strong discrimination power


def test_non_normal_higher_than_normal():
    """Uniform / shifted / scaled samples score strictly higher than N(0,1)."""
    torch.manual_seed(42)
    t, weights = epps_pulley_quadrature()
    normal = _slice_statistics(torch.randn(2000, 1), t, weights)
    uniform = _slice_statistics(torch.rand(2000, 1) * 2 - 1, t, weights)
    shifted = _slice_statistics(torch.randn(2000, 1) + 5.0, t, weights)
    scaled = _slice_statistics(torch.randn(2000, 1) * 10.0, t, weights)
    assert normal < uniform
    assert normal < shifted
    assert normal < scaled


def test_isotropic_lower_than_anisotropic():
    """A near-isotropic batch scores far below a rank-deficient (collapsed) one."""
    torch.manual_seed(0)
    g = lambda: torch.Generator().manual_seed(123)
    iso = torch.randn(4096, 16)
    collapsed = iso.clone()
    collapsed[:, 1:] = 0.0  # rank-1 collapse
    loss_iso = sigreg_loss(iso, num_slices=512, generator=g())
    loss_collapsed = sigreg_loss(collapsed, num_slices=512, generator=g())
    assert loss_collapsed > 100 * loss_iso


# --------------------------------------------------------------------------- #
# Collapse avoidance: minimizing SIGReg drives the batch toward N(0, I).
# --------------------------------------------------------------------------- #
def test_gradient_descent_reaches_isotropy():
    """Optimizing only SIGReg drives an anisotropic batch toward N(0, I).

    Demonstrates anti-collapse directly: a near-collapsed dimension (variance
    ~0.04) is inflated back toward 1, while an over-spread dimension is pulled
    down -- the whole covariance approaches the identity and the mean approaches 0.
    """
    torch.manual_seed(0)
    scales = torch.tensor([1.7, 0.2, 1.4, 0.5, 0.2, 1.0, 0.6, 1.5])
    z = torch.nn.Parameter(torch.randn(2048, 8) @ torch.diag(scales))
    opt = torch.optim.Adam([z], lr=0.03)
    crit = SIGReg(num_slices=256)
    gen = torch.Generator().manual_seed(7)

    def cov_error():
        return (torch.cov(z.detach().T) - torch.eye(8)).abs().mean().item()

    start_loss = crit(z, generator=gen).item()
    start_cov = cov_error()
    start_diag = torch.cov(z.detach().T).diag()
    collapsed_dim = int(start_diag.argmin())  # the near-collapsed (lowest-var) dim

    for _ in range(400):
        opt.zero_grad()
        crit(z, generator=gen).backward()
        opt.step()

    end_diag = torch.cov(z.detach().T).diag()
    assert crit(z, generator=gen).item() < 0.25 * start_loss
    assert cov_error() < 0.05  # covariance is now close to the identity
    assert start_diag[collapsed_dim] < 0.1 and end_diag[collapsed_dim] > 0.7  # anti-collapse
    assert z.detach().mean().abs() < 0.1  # mean pulled toward 0


# --------------------------------------------------------------------------- #
# Theorem 4: the Epps-Pulley statistic has bounded, stable gradients.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "make",
    [
        lambda: torch.randn(3000),
        lambda: torch.randn(3000) * 3.0,       # high variance
        lambda: torch.randn(3000) + 5.0,       # shifted mean
        lambda: torch.empty(3000).uniform_(-2, 2),
    ],
)
def test_gradient_bound_theorem4(make):
    """|d EP / d z_i| respects Theorem 4's bound for our window w(t)=exp(-t^2/2).

    The package returns the N-scaled statistic EP = N * integral(...). Theorem 4
    is stated for the *un-scaled* integral, whose per-sample gradient is <= 4*s^2/N
    with s^2 = integral|t|w(t)dt = 2 for this window (bound 8/N). Equivalently the
    N-scaled statistic has an N-independent bound 4*s^2 = 8. We assert both.
    """
    torch.manual_seed(0)
    sigma_sq = 2.0  # for w(t)=exp(-t^2/2): integral_{-inf}^{inf} |t| w(t) dt = 2
    w = make().double().requires_grad_(True)
    N = w.numel()
    t, weights = epps_pulley_quadrature(17, 3.0, dtype=torch.float64)
    ep_scaled = _slice_statistics(w.reshape(-1, 1), t, weights).sum()  # has the *N
    (grad,) = torch.autograd.grad(ep_scaled, w)

    max_abs = grad.abs().max().item()
    assert max_abs <= 4 * sigma_sq, max_abs               # N-scaled: <= 8
    assert max_abs / N <= 4 * sigma_sq / N + 1e-12        # unscaled: <= 8/N


# --------------------------------------------------------------------------- #
# Reproducibility, shapes, reductions, pinned golden, validation.
# --------------------------------------------------------------------------- #
def test_seeded_generator_is_reproducible():
    x = torch.randn(512, 12)
    a = sigreg_loss(x, num_slices=256, generator=torch.Generator().manual_seed(99))
    b = sigreg_loss(x, num_slices=256, generator=torch.Generator().manual_seed(99))
    assert torch.equal(a, b)


def test_default_generator_resamples_each_call():
    """With generator=None directions are fresh each call (stochastic loss)."""
    torch.manual_seed(0)
    x = torch.randn(512, 12)
    a = sigreg_loss(x, num_slices=64)
    b = sigreg_loss(x, num_slices=64)
    assert not torch.equal(a, b)


def test_reductions_and_batched_shapes():
    torch.manual_seed(0)
    x = torch.randn(256, 10)
    none = sigreg_loss(x, num_slices=32, reduction="none",
                       generator=torch.Generator().manual_seed(0))
    assert none.shape == (32,)
    mean = sigreg_loss(x, num_slices=32, reduction="mean",
                       generator=torch.Generator().manual_seed(0))
    summ = sigreg_loss(x, num_slices=32, reduction="sum",
                       generator=torch.Generator().manual_seed(0))
    assert torch.allclose(mean, none.mean())
    assert torch.allclose(summ, none.sum())
    # Leading batch dim is preserved.
    batched = sigreg_loss(torch.randn(4, 256, 10), num_slices=32,
                          generator=torch.Generator().manual_seed(0))
    assert batched.shape == (4,)


def test_pinned_golden_value():
    """Regression guard. Platform-pinned (float64, CPU); see verify_golden.py.

    Hand-verified in SPEC.md Sec. 6.2 against the closed-form integrand and a
    high-accuracy scipy.quad reference.
    """
    g = torch.Generator().manual_seed(1234)
    z = torch.randn(4096, 16, dtype=torch.float64, generator=g)
    loss = sigreg_loss(z, num_slices=1024,
                       generator=torch.Generator().manual_seed(0)).item()
    assert math.isclose(loss, 0.89415693, rel_tol=1e-4), loss


def test_module_matches_functional():
    torch.manual_seed(0)
    x = torch.randn(300, 9)
    mod = SIGReg(num_slices=128)
    a = mod(x, generator=torch.Generator().manual_seed(5))
    b = sigreg_loss(x, num_slices=128, generator=torch.Generator().manual_seed(5))
    assert torch.allclose(a, b)


@pytest.mark.parametrize("bad", [{"n_knots": 16}, {"n_knots": 2}, {"t_max": 0.0}])
def test_invalid_quadrature_config(bad):
    with pytest.raises(ValueError):
        epps_pulley_quadrature(**bad)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        sigreg_loss(torch.randn(10))  # needs (..., N, d)
    with pytest.raises(ValueError):
        sigreg_loss(torch.randn(10, 4), reduction="bogus")  # type: ignore[arg-type]


def test_grad_flows_to_embeddings():
    x = torch.randn(128, 6, requires_grad=True)
    sigreg_loss(x, num_slices=32, generator=torch.Generator().manual_seed(0)).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
