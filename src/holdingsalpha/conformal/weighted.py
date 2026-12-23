"""Weighted conformal quantiles with recency and regime similarity weights."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def weighted_quantile(scores: Array, weights: Array, alpha: float, test_weight: float = 1.0) -> float:
    """Smallest score whose normalised weight mass reaches 1 - alpha.

    The test point carries test_weight on an infinite score. With equal weights
    this equals the ordinary conformal quantile.
    """
    order = np.argsort(scores)
    s = scores[order]
    w = weights[order]
    cum = np.cumsum(w) / (w.sum() + test_weight)
    idx = np.nonzero(cum >= (1.0 - alpha) - 1e-12)[0]
    if idx.size == 0:
        return math.inf
    return float(s[idx[0]])


def recency_weights(ages: Array, halflife: float) -> Array:
    """Exponential decay weights 0.5 ** (age / halflife)."""
    return np.asarray(0.5 ** (ages / halflife), dtype=np.float64)


def regime_weights(calib_regime: Array, test_regime: float, bandwidth: float) -> Array:
    """Gaussian kernel weights on distance between regime features."""
    return np.asarray(np.exp(-0.5 * ((calib_regime - test_regime) / bandwidth) ** 2), dtype=np.float64)


def weighted_interval(
    pred: float,
    calib_scores: Array,
    ages: Array,
    calib_regime: Array,
    test_regime: float,
    alpha: float,
    halflife: float,
    bandwidth: float,
) -> tuple[float, float]:
    """Interval from weights that multiply recency decay and regime similarity."""
    w = recency_weights(ages, halflife) * regime_weights(calib_regime, test_regime, bandwidth)
    q = weighted_quantile(calib_scores, w, alpha, test_weight=1.0)
    return pred - q, pred + q
