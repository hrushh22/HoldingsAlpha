"""Variance risk premium aligned with later realised variance and no lookahead."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def variance_from_vol_index(index_points: ArrayLike) -> Array:
    """Convert a volatility index quoted in percent (such as DVOL) to annualised variance."""
    return np.asarray((np.asarray(index_points, dtype=np.float64) / 100.0) ** 2, dtype=np.float64)


def future_realized_variance(realized_var: ArrayLike, horizon: int) -> Array:
    """Mean realised variance over days t+1 to t+horizon for each day t. NaN when the window is incomplete."""
    rv = np.asarray(realized_var, dtype=np.float64)
    out = np.full(rv.size, np.nan)
    if rv.size > horizon:
        windows = sliding_window_view(rv, horizon).mean(axis=1)
        out[: rv.size - horizon] = windows[1:]
    return out


def variance_risk_premium(implied_var: ArrayLike, realized_var: ArrayLike, horizon: int) -> Array:
    """Implied variance observed at the end of day t minus realised variance over the following horizon days.

    Both inputs are daily series on the same index. realized_var[d] covers day d so the window starts
    at day t+1 and never overlaps the observation of the implied variance.
    """
    iv = np.asarray(implied_var, dtype=np.float64)
    rv = np.asarray(realized_var, dtype=np.float64)
    if iv.shape != rv.shape:
        raise ValueError("implied and realised series must have the same length")
    return iv - future_realized_variance(rv, horizon)
