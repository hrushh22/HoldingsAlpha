"""Probability of backtest overfitting by combinatorially symmetric cross-validation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PBOResult:
    """Outcome of the CSCV procedure."""

    pbo: float
    logits: FloatArray
    degradation_slope: float
    is_perf: FloatArray
    oos_perf: FloatArray
    n_combinations: int


def _sharpe(total: FloatArray, total_sq: FloatArray, n: int) -> FloatArray:
    mean = total / n
    var = (total_sq - n * mean**2) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(mean / np.sqrt(np.clip(var, 1e-300, None)), dtype=np.float64)


def probability_of_backtest_overfitting(perf_matrix: FloatArray, n_splits: int = 16) -> PBOResult:
    """CSCV on a T by M matrix of strategy returns, scored by Sharpe ratio.

    Rows are cut into n_splits equal blocks. Every way of choosing half the blocks
    as in-sample is tried. The strategy that is best in-sample is ranked among all
    strategies out of sample and the PBO is the share of combinations where that
    rank is at or below the median.
    """
    mat = np.asarray(perf_matrix, dtype=np.float64)
    if n_splits % 2 or n_splits < 2:
        raise ValueError("n_splits must be even and at least 2")
    n_rows, n_strats = mat.shape
    block = n_rows // n_splits
    if block < 2:
        raise ValueError("not enough rows for n_splits")
    mat = mat[: block * n_splits]
    blocks = mat.reshape(n_splits, block, n_strats)
    sums = blocks.sum(axis=1)
    sums_sq = (blocks**2).sum(axis=1)
    half = n_splits // 2
    logits: list[float] = []
    is_best: list[float] = []
    oos_best: list[float] = []
    all_idx = set(range(n_splits))
    for train in combinations(range(n_splits), half):
        tr = list(train)
        te = sorted(all_idx.difference(train))
        is_perf = _sharpe(sums[tr].sum(axis=0), sums_sq[tr].sum(axis=0), block * half)
        oos_perf = _sharpe(sums[te].sum(axis=0), sums_sq[te].sum(axis=0), block * half)
        best = int(np.nanargmax(is_perf))
        rank = float(stats.rankdata(oos_perf)[best])
        w = rank / (n_strats + 1.0)
        logits.append(float(np.log(w / (1.0 - w))))
        is_best.append(float(is_perf[best]))
        oos_best.append(float(oos_perf[best]))
    logit_arr = np.array(logits)
    is_arr = np.array(is_best)
    oos_arr = np.array(oos_best)
    slope = float(stats.linregress(is_arr, oos_arr).slope) if np.ptp(is_arr) > 0 else float("nan")
    return PBOResult(
        pbo=float(np.mean(logit_arr <= 0.0)),
        logits=logit_arr,
        degradation_slope=slope,
        is_perf=is_arr,
        oos_perf=oos_arr,
        n_combinations=len(logits),
    )
