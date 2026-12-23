"""Newey-West standard errors with the Bartlett kernel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def default_lags(n_obs: int) -> int:
    """Lag rule floor(4 * (T / 100) ** (2 / 9))."""
    return int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))


def _resolve_lags(n_obs: int, lags: int | None) -> int:
    chosen = default_lags(n_obs) if lags is None else lags
    if chosen < 0:
        raise ValueError("lags must be non-negative")
    return min(chosen, max(n_obs - 1, 0))


def long_run_covariance(u: FloatArray, lags: int) -> FloatArray:
    """Bartlett-weighted long-run covariance of the rows of u, divided by T."""
    n_obs = u.shape[0]
    total = u.T @ u / n_obs
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = u[lag:].T @ u[:-lag] / n_obs
        total = total + weight * (gamma + gamma.T)
    return np.asarray(total, dtype=np.float64)


def newey_west_se(x: FloatArray, lags: int | None = None) -> float:
    """Standard error of the mean of a time series."""
    arr = np.asarray(x, dtype=np.float64)
    n_obs = arr.shape[0]
    if n_obs < 2:
        return float("nan")
    resolved = _resolve_lags(n_obs, lags)
    centered = (arr - arr.mean())[:, None]
    variance = long_run_covariance(centered, resolved)[0, 0]
    return float(np.sqrt(max(variance, 0.0) / n_obs))


def newey_west_tstat(x: FloatArray, lags: int | None = None) -> float:
    """t-statistic of the mean using the Newey-West standard error."""
    arr = np.asarray(x, dtype=np.float64)
    se = newey_west_se(arr, lags)
    if not np.isfinite(se) or se == 0.0:
        return float("nan")
    return float(arr.mean() / se)


@dataclass(frozen=True)
class OLSResult:
    """OLS fit with heteroskedasticity and autocorrelation robust errors."""

    coef: FloatArray
    se: FloatArray
    tstat: FloatArray
    r2: float
    resid: FloatArray


def ols_hac(y: FloatArray, x: FloatArray, lags: int | None = None, add_const: bool = True) -> OLSResult:
    """OLS of y on x with a Newey-West covariance. The constant is the first coefficient."""
    y_arr = np.asarray(y, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    n_obs = y_arr.shape[0]
    design = np.column_stack([np.ones(n_obs), x_arr]) if add_const else x_arr
    coef, *_ = np.linalg.lstsq(design, y_arr, rcond=None)
    resid = y_arr - design @ coef
    bread = np.linalg.inv(design.T @ design)
    resolved = _resolve_lags(n_obs, lags)
    meat = n_obs * long_run_covariance(design * resid[:, None], resolved)
    cov = bread @ meat @ bread
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(se > 0, coef / se, np.nan)
    centered = y_arr - y_arr.mean() if add_const else y_arr
    tss = float(centered @ centered)
    r2 = 1.0 - float(resid @ resid) / tss if tss > 0 else float("nan")
    return OLSResult(coef=coef, se=se, tstat=tstat, r2=r2, resid=resid)
