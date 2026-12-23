"""Markouts of fills: the signed mid move after each fill, in basis points."""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


def markouts(fill_times: F64, fill_sides: I64, mid_times: F64, mid: F64, horizons: F64) -> F64:
    """Markout matrix of shape (fills, horizons) in basis points.

    fill_sides is +1 when we bought and -1 when we sold. The markout is
    side * (mid at t + h minus mid at t) / mid at t * 1e4, using the last mid at or before each time.
    Entries whose horizon runs past the last mid are NaN.
    """
    i0 = np.clip(np.searchsorted(mid_times, fill_times, side="right") - 1, 0, len(mid) - 1)
    m0 = mid[i0]
    out = np.full((len(fill_times), len(horizons)), np.nan)
    for j, h in enumerate(horizons):
        target = fill_times + h
        ok = target <= mid_times[-1]
        i1 = np.clip(np.searchsorted(mid_times, target, side="right") - 1, 0, len(mid) - 1)
        out[:, j] = np.where(ok, fill_sides * (mid[i1] - m0) / m0 * 1e4, np.nan)
    return out


def markout_by_side(values: F64, fill_sides: I64) -> dict[str, F64]:
    """Average markout per horizon for buys, sells and all fills, ignoring NaN."""
    out: dict[str, F64] = {}
    for name, mask in (
        ("buy", fill_sides > 0),
        ("sell", fill_sides < 0),
        ("all", np.ones(len(fill_sides), dtype=bool)),
    ):
        sub = values[mask]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns give NaN
            out[name] = np.nanmean(sub, axis=0) if len(sub) else np.full(values.shape[1], np.nan)
    return out


def toxicity_summary(values: F64, horizons: F64) -> dict[str, float]:
    """Mean markout and share of losing fills at each horizon, keyed like mean_5 and loss_share_5."""
    out: dict[str, float] = {}
    for j, h in enumerate(horizons):
        col = values[:, j]
        col = col[~np.isnan(col)]
        label = f"{h:g}"
        out[f"mean_{label}"] = float(np.mean(col)) if len(col) else float("nan")
        out[f"loss_share_{label}"] = float(np.mean(col < 0)) if len(col) else float("nan")
    return out
