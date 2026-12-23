"""Realised variance, bipower variation and HAR-RV forecasting for a 365 day year."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

SECONDS_PER_DAY = 86_400.0
SECONDS_PER_YEAR = 365.0 * SECONDS_PER_DAY
_MU1_SQ = 2.0 / np.pi


def _returns(prices: ArrayLike, base_seconds: float, sample_seconds: float) -> tuple[Array, float]:
    step = round(sample_seconds / base_seconds)
    if step < 1 or abs(step * base_seconds - sample_seconds) > 1e-9:
        raise ValueError("sample_seconds must be a positive multiple of base_seconds")
    p = np.asarray(prices, dtype=np.float64)[::step]
    return np.diff(np.log(p)), step * base_seconds


def realized_variance(
    prices: ArrayLike, base_seconds: float, sample_seconds: float | None = None, annualise: bool = True
) -> float:
    """Sum of squared log returns sampled every sample_seconds, scaled to an annualised variance rate."""
    r, dt = _returns(prices, base_seconds, sample_seconds or base_seconds)
    total = float(np.sum(r * r))
    return total * SECONDS_PER_YEAR / (r.size * dt) if annualise else total


def bipower_variation(
    prices: ArrayLike, base_seconds: float, sample_seconds: float | None = None, annualise: bool = True
) -> float:
    """Bipower variation, a jump robust estimator of integrated variance."""
    r, dt = _returns(prices, base_seconds, sample_seconds or base_seconds)
    total = float(np.sum(np.abs(r[1:]) * np.abs(r[:-1]))) / _MU1_SQ * r.size / (r.size - 1)
    return total * SECONDS_PER_YEAR / (r.size * dt) if annualise else total


def daily_realized_variance(prices: ArrayLike, base_seconds: float, sample_seconds: float | None = None) -> Array:
    """Annualised realised variance for each full day in a price series that starts at a day boundary."""
    p = np.asarray(prices, dtype=np.float64)
    per_day = round(SECONDS_PER_DAY / base_seconds)
    n_days = (p.size - 1) // per_day
    return np.array(
        [realized_variance(p[d * per_day : (d + 1) * per_day + 1], base_seconds, sample_seconds) for d in range(n_days)]
    )


def har_rv_features(rv: ArrayLike, windows: tuple[int, int, int] = (1, 7, 30)) -> Array:
    """Daily weekly and monthly trailing means of rv up to and including each day. Early rows are NaN."""
    x = np.asarray(rv, dtype=np.float64)
    cols = []
    for w in windows:
        c = np.full(x.size, np.nan)
        csum = np.concatenate([[0.0], np.cumsum(x)])
        c[w - 1 :] = (csum[w:] - csum[:-w]) / w
        cols.append(c)
    return np.column_stack(cols)


@dataclass(frozen=True)
class HARFit:
    """OLS coefficients (intercept then one per window) and the forecast made at each day for the next."""

    coef: Array
    forecast: Array
    r2: float


def fit_har_rv(rv: ArrayLike, windows: tuple[int, int, int] = (1, 7, 30)) -> HARFit:
    """Regress next day rv on the daily weekly and monthly averages with OLS."""
    x = np.asarray(rv, dtype=np.float64)
    feats = har_rv_features(x, windows)
    design = np.column_stack([np.ones(x.size), feats])
    rows = np.flatnonzero(np.isfinite(design).all(axis=1))
    rows = rows[rows < x.size - 1]
    X, y = design[rows], x[rows + 1]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    r2 = 1.0 - float(resid @ resid) / float(np.sum((y - y.mean()) ** 2))
    forecast = np.full(x.size, np.nan)
    ok = np.isfinite(design).all(axis=1)
    forecast[ok] = design[ok] @ coef
    return HARFit(coef.astype(np.float64), forecast, r2)
