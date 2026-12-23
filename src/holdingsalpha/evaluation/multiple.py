"""Multiple testing corrections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class MultipleTestResult:
    """Adjusted p-values and rejections at the chosen level."""

    adjusted: FloatArray
    reject: BoolArray


def holm_bonferroni(pvalues: FloatArray, alpha: float = 0.05) -> MultipleTestResult:
    """Holm step-down adjustment controlling the family-wise error rate."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.shape[0]
    order = np.argsort(p)
    scaled = (m - np.arange(m)) * p[order]
    adj_sorted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adj_sorted
    return MultipleTestResult(adjusted, adjusted <= alpha)


def benjamini_hochberg(pvalues: FloatArray, alpha: float = 0.05) -> MultipleTestResult:
    """Benjamini-Hochberg step-up adjustment controlling the false discovery rate."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.shape[0]
    order = np.argsort(p)
    scaled = p[order] * m / (np.arange(m) + 1.0)
    adj_sorted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adj_sorted
    return MultipleTestResult(adjusted, adjusted <= alpha)
