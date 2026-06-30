"""Independent numpy oracle for the Epps-Pulley / SIGReg statistic.

Deliberately written from the math (SPEC.md Sec. 3), with no shared code with the
``jepa_science`` package, so that agreement between the two is real evidence of
correctness rather than a tautology. Used by the test suite.
"""
from __future__ import annotations

import numpy as np


def epps_pulley_oracle(
    projections: np.ndarray, n_knots: int = 17, t_max: float = 3.0
) -> np.ndarray:
    """N-scaled Epps-Pulley statistic per slice, computed independently in numpy.

    Args:
        projections: shape ``(N, K)`` -- N samples projected onto K directions.
        n_knots, t_max: quadrature config (must match the package call).

    Returns:
        Per-slice statistics, shape ``(K,)``.
    """
    proj = np.asarray(projections, dtype=np.float64)
    N = proj.shape[0]
    t = np.linspace(0.0, t_max, n_knots)            # knots on [0, t_max]
    dt = t_max / (n_knots - 1)
    trap = np.full(n_knots, 2.0 * dt)               # doubled trapezoid (even integrand)
    trap[0] = trap[-1] = dt
    window = np.exp(-0.5 * t**2)                    # w(t) = exp(-t^2/2)

    # tw[n, k, i] = projection[n, k] * t[i]
    tw = proj[:, :, None] * t[None, None, :]
    cos_mean = np.cos(tw).mean(axis=0)              # (K, n_knots) = Re phi_hat
    sin_mean = np.sin(tw).mean(axis=0)              # Im phi_hat
    sq_err = (cos_mean - window) ** 2 + sin_mean**2
    return N * (sq_err * (trap * window)).sum(axis=1)
