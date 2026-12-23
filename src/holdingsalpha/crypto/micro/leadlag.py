"""Hayashi-Yoshida covariance for asynchronous series and a lead-lag scan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


def hayashi_yoshida(t_x: F64, x: F64, t_y: F64, y: F64) -> float:
    """Hayashi-Yoshida covariance of two series observed at different times.

    Sums the products of increments over every pair of observation intervals that overlap.
    Times must be increasing within each series.
    """
    dx, dy = np.diff(x), np.diff(y)
    i = j = 0
    total = 0.0
    nx, ny = len(dx), len(dy)
    while i < nx and j < ny:
        s = max(t_x[i], t_y[j])
        e = min(t_x[i + 1], t_y[j + 1])
        if e > s:
            total += float(dx[i] * dy[j])
        if t_x[i + 1] <= t_y[j + 1]:
            i += 1
        else:
            j += 1
    return total


def hayashi_yoshida_correlation(t_x: F64, x: F64, t_y: F64, y: F64) -> float:
    """HY covariance scaled by the realized variances of the two series."""
    vx = float(np.sum(np.diff(x) ** 2))
    vy = float(np.sum(np.diff(y) ** 2))
    if vx <= 0 or vy <= 0:
        return 0.0
    return hayashi_yoshida(t_x, x, t_y, y) / float(np.sqrt(vx * vy))


@dataclass(frozen=True)
class LeadLagResult:
    """Correlation at each lag, the best lag and the lead-lag ratio."""

    lags: F64
    correlations: F64
    best_lag: float
    ratio: float


def lead_lag(t_x: F64, x: F64, t_y: F64, y: F64, lags: F64) -> LeadLagResult:
    """Shift series y by each lag and report where the HY correlation with x peaks.

    The correlation at lag L pairs x(t) with y(t + L). A positive best lag means y
    follows x. The ratio is the sum of squared correlations at positive lags over
    the sum at negative lags, so a value above one means x leads.
    """
    corr = np.array([hayashi_yoshida_correlation(t_x, x, t_y - lag, y) for lag in lags], dtype=np.float64)
    best = float(lags[int(np.argmax(corr))])
    pos = float(np.sum(corr[lags > 0] ** 2))
    neg = float(np.sum(corr[lags < 0] ** 2))
    ratio = pos / neg if neg > 0 else float("inf")
    return LeadLagResult(lags=lags, correlations=corr, best_lag=best, ratio=ratio)
