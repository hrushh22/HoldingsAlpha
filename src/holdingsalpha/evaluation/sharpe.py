"""Sharpe ratio statistics of Bailey and Lopez de Prado."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]

EULER_MASCHERONI = 0.5772156649015329


def sharpe_ratio(returns: FloatArray, rf: float = 0.0) -> float:
    """Per-period mean excess return over its sample standard deviation."""
    arr = np.asarray(returns, dtype=np.float64) - rf
    std = arr.std(ddof=1)
    return float(arr.mean() / std) if std > 0 else float("nan")


def annualize(sr: float, periods_per_year: float) -> float:
    """Scale a per-period Sharpe ratio to a year."""
    return float(sr * np.sqrt(periods_per_year))


def _moments(returns: FloatArray) -> tuple[float, float, float, int]:
    arr = np.asarray(returns, dtype=np.float64)
    sr = sharpe_ratio(arr)
    skew = float(stats.skew(arr, bias=True))
    kurt = float(stats.kurtosis(arr, fisher=False, bias=True))
    return sr, skew, kurt, arr.shape[0]


def _sr_std(sr: float, skew: float, kurt: float, n_obs: int) -> float:
    var = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2) / (n_obs - 1.0)
    return float(np.sqrt(max(var, 0.0)))


def probabilistic_sharpe_ratio(returns: FloatArray, benchmark_sr: float = 0.0) -> float:
    """Probability that the true per-period Sharpe ratio exceeds the benchmark, given skew and kurtosis."""
    sr, skew, kurt, n_obs = _moments(returns)
    scale = _sr_std(sr, skew, kurt, n_obs)
    if scale == 0.0:
        return float("nan")
    return float(stats.norm.cdf((sr - benchmark_sr) / scale))


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """Expected maximum Sharpe ratio of n_trials unskilled strategies."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if n_trials == 1:
        return 0.0
    g = EULER_MASCHERONI
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_sharpe) * ((1.0 - g) * z1 + g * z2))


def deflated_sharpe_ratio(returns: FloatArray, n_trials: int, var_trials_sharpe: float) -> float:
    """PSR against the expected best Sharpe ratio of n_trials trials.

    var_trials_sharpe is the variance across trials of the per-period Sharpe ratio.
    """
    return probabilistic_sharpe_ratio(returns, expected_max_sharpe(n_trials, var_trials_sharpe))


def min_track_record_length(returns: FloatArray, benchmark_sr: float = 0.0, confidence: float = 0.95) -> float:
    """Number of observations needed for the PSR to reach the confidence level."""
    sr, skew, kurt, _ = _moments(returns)
    if sr <= benchmark_sr:
        return float("inf")
    z = stats.norm.ppf(confidence)
    return float(1.0 + (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2) * (z / (sr - benchmark_sr)) ** 2)
