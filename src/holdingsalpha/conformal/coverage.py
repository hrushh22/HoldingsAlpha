"""Coverage and width diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class PeriodStats:
    coverage: float
    avg_width: float
    n: int


def covered(y: Array, lo: Array, hi: Array) -> NDArray[np.bool_]:
    return (y >= lo) & (y <= hi)


def coverage_by_period(y: Array, lo: Array, hi: Array, periods: NDArray[Any]) -> dict[Any, PeriodStats]:
    """Coverage and mean width for each period label."""
    cov = covered(y, lo, hi)
    out: dict[Any, PeriodStats] = {}
    for p in np.unique(periods):
        m = periods == p
        out[p] = PeriodStats(float(cov[m].mean()), float((hi - lo)[m].mean()), int(m.sum()))
    return out


def rolling_coverage(y: Array, lo: Array, hi: Array, window: int) -> Array:
    """Trailing coverage over window observations. Leading values are NaN."""
    cov = covered(y, lo, hi).astype(np.float64)
    csum = np.cumsum(np.concatenate([[0.0], cov]))
    out = np.full(cov.shape[0], np.nan)
    out[window - 1 :] = (csum[window:] - csum[:-window]) / window
    return out
