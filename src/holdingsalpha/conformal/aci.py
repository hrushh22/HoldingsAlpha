"""Adaptive conformal inference (Gibbs and Candes 2021) for time series."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def aci_update(alpha_t: float, miss: bool, target: float, gamma: float) -> float:
    """One online step: alpha_{t+1} = alpha_t + gamma (target - miss)."""
    return alpha_t + gamma * (target - float(miss))


def _level_quantile(scores: Array, alpha_t: float) -> float:
    # alpha_t outside (0, 1) is clipped so the width stays finite
    level = min(1.0, max(0.0, 1.0 - alpha_t))
    return float(np.quantile(scores, level, method="higher"))


def aci_intervals(
    y: Array,
    pred: Array,
    calib_scores: Array,
    alpha: float,
    gamma: float,
    window: int | None = None,
) -> tuple[Array, Array, Array]:
    """Online intervals pred plus or minus a score quantile at the adaptive level.

    The score history starts from the calibration scores and grows with each new
    absolute residual. With a window the quantile is taken over the trailing window only.
    Returns lower, upper and the alpha path.
    """
    t = y.shape[0]
    lo = np.empty(t)
    hi = np.empty(t)
    alphas = np.empty(t)
    scores = list(calib_scores)
    a = alpha
    for i in range(t):
        hist = np.asarray(scores if window is None else scores[-window:])
        q = _level_quantile(hist, a)
        lo[i], hi[i], alphas[i] = pred[i] - q, pred[i] + q, a
        s = abs(y[i] - pred[i])
        a = aci_update(a, not (lo[i] <= y[i] <= hi[i]), alpha, gamma)
        scores.append(s)
    return lo, hi, alphas


def rolling_aci_intervals(
    y: Array, pred: Array, calib_scores: Array, alpha: float, gamma: float, window: int
) -> tuple[Array, Array, Array]:
    """ACI whose quantile is recomputed from a trailing window of scores."""
    return aci_intervals(y, pred, calib_scores, alpha, gamma, window=window)
