"""Block bootstrap index generators and confidence intervals."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Statistic = Callable[[FloatArray], float]


def moving_block_bootstrap_indices(n_obs: int, block_len: int, n_boot: int, seed: int) -> IntArray:
    """Index matrix of shape (n_boot, n_obs) built from overlapping blocks of fixed length."""
    if not 1 <= block_len <= n_obs:
        raise ValueError("block_len must be between 1 and n_obs")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_obs // block_len)
    starts = rng.integers(0, n_obs - block_len + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_boot, -1)
    return np.asarray(idx[:, :n_obs], dtype=np.int64)


def stationary_block_bootstrap_indices(n_obs: int, mean_block_len: float, n_boot: int, seed: int) -> IntArray:
    """Politis-Romano indices with geometric block lengths wrapped around the sample."""
    if mean_block_len < 1:
        raise ValueError("mean_block_len must be at least 1")
    rng = np.random.default_rng(seed)
    restart = rng.random((n_boot, n_obs)) < 1.0 / mean_block_len
    restart[:, 0] = True
    draws = rng.integers(0, n_obs, size=(n_boot, n_obs))
    pos = np.arange(n_obs)[None, :]
    seg_start = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)
    base = np.take_along_axis(draws, seg_start, axis=1)
    return np.asarray((base + pos - seg_start) % n_obs, dtype=np.int64)


def _indices(method: str, n_obs: int, block_len: float, n_boot: int, seed: int) -> IntArray:
    if method == "stationary":
        return stationary_block_bootstrap_indices(n_obs, block_len, n_boot, seed)
    if method == "moving":
        return moving_block_bootstrap_indices(n_obs, int(block_len), n_boot, seed)
    raise ValueError("method must be 'stationary' or 'moving'")


def default_block_len(n_obs: int) -> float:
    """Rule of thumb T ** (1 / 3) with a floor of 2."""
    return max(2.0, float(n_obs) ** (1.0 / 3.0))


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate, percentile interval and bootstrap draws."""

    estimate: float
    lower: float
    upper: float
    draws: FloatArray
    pvalue: float


def bootstrap_ci(
    x: FloatArray,
    stat: Statistic = lambda a: float(np.mean(a)),
    method: str = "stationary",
    block_len: float | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile confidence interval for any statistic of a 1-D series."""
    arr = np.asarray(x, dtype=np.float64)
    length = default_block_len(arr.shape[0]) if block_len is None else block_len
    idx = _indices(method, arr.shape[0], length, n_boot, seed)
    draws = np.array([stat(arr[row]) for row in idx], dtype=np.float64)
    lower, upper = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    pvalue = _two_sided_p(draws)
    return BootstrapResult(float(stat(arr)), float(lower), float(upper), draws, pvalue)


def _two_sided_p(draws: FloatArray) -> float:
    """Two-sided p-value for the null that the statistic is zero."""
    n = draws.shape[0]
    below = (np.sum(draws <= 0.0) + 1.0) / (n + 1.0)
    above = (np.sum(draws >= 0.0) + 1.0) / (n + 1.0)
    return float(min(1.0, 2.0 * min(below, above)))


def paired_bootstrap_diff(
    a: FloatArray,
    b: FloatArray,
    stat: Statistic = lambda v: float(np.mean(v)),
    method: str = "stationary",
    block_len: float | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Bootstrap stat(a) minus stat(b) with the same resampled periods for both series."""
    av = np.asarray(a, dtype=np.float64)
    bv = np.asarray(b, dtype=np.float64)
    if av.shape != bv.shape:
        raise ValueError("a and b must cover the same periods")
    length = default_block_len(av.shape[0]) if block_len is None else block_len
    idx = _indices(method, av.shape[0], length, n_boot, seed)
    draws = np.array([stat(av[row]) - stat(bv[row]) for row in idx], dtype=np.float64)
    lower, upper = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapResult(float(stat(av) - stat(bv)), float(lower), float(upper), draws, _two_sided_p(draws))
