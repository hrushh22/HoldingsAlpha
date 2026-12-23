"""Diebold-Mariano test of equal predictive accuracy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DMResult:
    """Statistic with the Harvey-Leybourne-Newbold correction and its p-value."""

    statistic: float
    pvalue: float
    mean_loss_diff: float


def diebold_mariano(e1: FloatArray, e2: FloatArray, h: int = 1, loss: str = "mse") -> DMResult:
    """Test equal accuracy of two forecast error series at horizon h.

    A negative statistic means the first model has the lower loss. The p-value is
    two-sided from a t distribution with T - 1 degrees of freedom.
    """
    a = np.asarray(e1, dtype=np.float64)
    b = np.asarray(e2, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("error series must be 1-D and of equal length")
    if h < 1:
        raise ValueError("h must be at least 1")
    if loss == "mse":
        d = a**2 - b**2
    elif loss == "mae":
        d = np.abs(a) - np.abs(b)
    else:
        raise ValueError("loss must be 'mse' or 'mae'")
    n = d.shape[0]
    centered = d - d.mean()
    var = float(centered @ centered) / n
    for k in range(1, h):
        var += 2.0 * float(centered[k:] @ centered[:-k]) / n
    var /= n
    if var <= 0.0:
        return DMResult(float("nan"), float("nan"), float(d.mean()))
    dm = float(d.mean() / np.sqrt(var))
    correction = np.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n)
    stat = float(dm * correction)
    pvalue = float(2.0 * stats.t.sf(abs(stat), df=n - 1))
    return DMResult(stat, pvalue, float(d.mean()))
