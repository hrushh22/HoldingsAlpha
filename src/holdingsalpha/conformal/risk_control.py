"""Conformal risk control for portfolio value at risk (Angelopoulos et al.)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def exceedance_loss(returns: Array, threshold: float, bound: float) -> Array:
    """Loss beyond the threshold, max(-r - threshold, 0), capped at bound. Non-increasing in threshold."""
    return np.minimum(np.maximum(-returns - threshold, 0.0), bound)


def crc_var_threshold(returns: Array, target: float, bound: float, grid: Array | None = None) -> float:
    """Smallest threshold with n/(n+1) * mean loss + bound/(n+1) <= target.

    The expected exceedance loss on a new exchangeable return is then at most target.
    The largest grid point is returned if no point qualifies.
    """
    n = returns.shape[0]
    if grid is None:
        grid = np.linspace(0.0, bound, 401)
    for lam in np.sort(grid):
        risk = exceedance_loss(returns, float(lam), bound).mean()
        if n / (n + 1.0) * risk + bound / (n + 1.0) <= target:
            return float(lam)
    return float(grid.max())


class OnlineCRC:
    """Online threshold update lambda <- lambda + eta (loss - target), kept non-negative."""

    def __init__(self, target: float, bound: float, eta: float, init: float = 0.0) -> None:
        self.target = target
        self.bound = bound
        self.eta = eta
        self.threshold = init

    def update(self, ret: float) -> float:
        """Observe a return, pay its loss at the current threshold and move the threshold."""
        loss = float(exceedance_loss(np.array([ret]), self.threshold, self.bound)[0])
        self.threshold = max(0.0, self.threshold + self.eta * (loss - self.target))
        return loss
