"""Paper broker for perpetual futures with fees and a square root impact model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FloatArray = np.ndarray


@dataclass
class Broker:
    """Holds equity and target weights. Costs are charged on traded notional."""

    equity: float = 1_000_000.0
    fee: float = 0.0004
    impact: float = 0.1
    weights: FloatArray = field(default_factory=lambda: np.zeros(0))
    cost_paid: float = 0.0

    def trade_cost(self, notional: FloatArray, bar_volume: FloatArray) -> float:
        """Taker fee plus a square root impact charge that grows with participation in the bar volume."""
        part = np.abs(notional) / np.maximum(bar_volume, 1.0)
        return float(np.sum(self.fee * np.abs(notional) + self.impact * np.sqrt(part) * np.abs(notional) * 0.01))

    def rebalance(self, target: FloatArray, bar_volume: FloatArray, slices: int = 1) -> float:
        """Move to the target weights and return the cost in equity terms.

        Working the order in n slices divides the impact term by the square root of n.
        """
        if self.weights.size == 0:
            self.weights = np.zeros_like(target)
        notional = (target - self.weights) * self.equity
        absn = np.abs(notional)
        part = absn / np.maximum(np.nan_to_num(bar_volume, nan=1e12), 1.0)
        cost = float(np.sum(self.fee * absn + self.impact * np.sqrt(part) * absn * 0.01 / np.sqrt(slices)))
        self.equity -= cost
        self.cost_paid += cost
        self.weights = target.copy()
        return cost

    def step(self, ret: FloatArray, funding: FloatArray) -> float:
        """Mark one bar. Longs pay positive funding and shorts receive it. Returns the bar PnL."""
        r = np.nan_to_num(ret, nan=0.0)
        pnl = float(np.sum(self.weights * (r - funding)) * self.equity)
        self.equity += pnl
        # weights drift with returns
        grown = self.weights * (1 + r)
        total = max(1e-9, 1 + float(np.sum(grown - self.weights)))
        self.weights = grown / total
        return pnl
