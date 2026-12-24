"""Expected shortfall of hedging PnL and paired bootstrap intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def expected_shortfall(pnl: ArrayLike, alpha: float = 0.95) -> float:
    """Mean loss in the worst 1 - alpha share of outcomes, as a positive number for losses."""
    loss = -np.asarray(pnl, dtype=np.float64)
    n = loss.size
    m = max(int(np.ceil((1.0 - alpha) * n - 1e-9)), 1)
    tail = np.partition(loss, n - m)[n - m :]
    return float(tail.mean())


def ru_cvar(pnl: ArrayLike, w: float, alpha: float = 0.95) -> float:
    """Rockafellar-Uryasev objective w + E[(L - w)^+] / (1 - alpha). Its minimum over w is the CVaR."""
    loss = -np.asarray(pnl, dtype=np.float64)
    return float(w + np.mean(np.maximum(loss - w, 0.0)) / (1.0 - alpha))


def paired_bootstrap(
    stat: Callable[[NDArray[np.intp]], Array], n: int, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[Array, Array, Array]:
    """Resample path indices and return the point value and the percentile interval of a vector statistic."""
    rng = np.random.default_rng(seed)
    point = np.asarray(stat(np.arange(n)), dtype=np.float64)
    draws = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)], dtype=np.float64)
    q = (1.0 - level) / 2.0
    return point, np.quantile(draws, q, axis=0), np.quantile(draws, 1.0 - q, axis=0)
