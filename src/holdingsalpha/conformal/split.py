"""Split conformal prediction intervals."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def conformal_quantile(scores: Array, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score, or infinity if that rank exceeds n."""
    n = scores.shape[0]
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-9)
    if k > n:
        return math.inf
    return float(np.sort(scores)[max(k, 1) - 1])


def abs_residual_interval(pred: Array, calib_y: Array, calib_pred: Array, alpha: float) -> tuple[Array, Array]:
    """Interval pred plus or minus the conformal quantile of absolute calibration residuals."""
    q = conformal_quantile(np.abs(calib_y - calib_pred), alpha)
    return pred - q, pred + q


def cqr_scores(y: Array, lo: Array, hi: Array) -> Array:
    """Conformalised quantile regression score max(lo - y, y - hi)."""
    return np.maximum(lo - y, y - hi)


def cqr_interval(
    lo: Array, hi: Array, calib_y: Array, calib_lo: Array, calib_hi: Array, alpha: float
) -> tuple[Array, Array]:
    """Widen predicted quantile bands by the conformal quantile of the CQR scores."""
    q = conformal_quantile(cqr_scores(calib_y, calib_lo, calib_hi), alpha)
    return lo - q, hi + q
