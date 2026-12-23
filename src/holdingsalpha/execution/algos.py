"""Parent order schedules and a shortfall simulator with linear impact."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def twap_schedule(total: float, n: int) -> Array:
    """Equal slices over n intervals."""
    if n <= 0:
        raise ValueError("n must be positive")
    return np.full(n, total / n, dtype=np.float64)


def vwap_schedule(total: float, volume_profile: Array) -> Array:
    """Slices proportional to a forecast volume profile."""
    v = np.asarray(volume_profile, dtype=np.float64)
    if v.ndim != 1 or v.size == 0 or np.any(v < 0) or v.sum() <= 0:
        raise ValueError("volume profile must be a non negative vector with positive sum")
    return total * v / v.sum()


def almgren_chriss_schedule(total: float, n: int, kappa: float) -> Array:
    """Optimal liquidation trajectory slices for urgency kappa times the horizon.

    Holdings follow sinh(kappa (T - t)) / sinh(kappa T) with T equal to n. The limit
    kappa to zero is TWAP. Larger kappa front loads the trades.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if kappa < 0:
        raise ValueError("kappa must be non negative")
    if kappa == 0:
        return twap_schedule(total, n)
    k = kappa / n
    t = np.arange(n + 1, dtype=np.float64)
    holdings = total * np.sinh(k * (n - t) * n) / np.sinh(k * n * n) if k * n * n < 700 else None
    if holdings is None:
        holdings = total * np.exp(-k * n * t)
        holdings[-1] = 0.0
    return np.asarray(-np.diff(holdings), dtype=np.float64)


def simulate_execution(
    slices: Array,
    prices: Array,
    temp_impact: float,
    perm_impact: float,
    side: int = 1,
) -> Array:
    """Per slice fill prices with linear temporary impact and cumulative permanent impact.

    prices holds the unaffected mid for each interval. side is 1 for a buy.
    """
    s = np.asarray(slices, dtype=np.float64)
    p = np.asarray(prices, dtype=np.float64)
    if s.shape != p.shape:
        raise ValueError("slices and prices must have the same shape")
    cum_before = np.concatenate([[0.0], np.cumsum(s)[:-1]])
    mid = p + side * perm_impact * (cum_before + s / 2)
    return np.asarray(mid + side * temp_impact * s, dtype=np.float64)


def implementation_shortfall(slices: Array, fills: Array, arrival: float, side: int = 1) -> float:
    """Cost in price units per share against the arrival price. Positive is worse."""
    s = np.asarray(slices, dtype=np.float64)
    if s.sum() == 0:
        return 0.0
    avg = float(np.dot(s, fills) / s.sum())
    return side * (avg - arrival)
