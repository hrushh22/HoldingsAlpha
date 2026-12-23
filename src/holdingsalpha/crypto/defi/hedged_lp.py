"""A range liquidity position hedged with a perpetual short."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from holdingsalpha.crypto.defi.univ3 import amounts_from_liquidity

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class HedgedLpResult:
    """PnL breakdown in numeraire units.

    total = lp_value_pnl + fees + hedge_pnl - funding_cost - trading_cost.
    fees at the given fee rate are included and break_even_fee_rate is the
    annualised fee rate on in-range position value that makes the total zero.
    """

    lp_value_pnl: float
    fees: float
    hedge_pnl: float
    funding_cost: float
    trading_cost: float
    total: float
    break_even_fee_rate: float
    n_rebalances: int


def simulate_hedged_lp(
    prices: FloatArray,
    dt: float,
    capital: float,
    price_lower: float,
    price_upper: float,
    fee_rate: float,
    funding_rate: float | FloatArray = 0.0,
    threshold: float = 0.05,
    trade_cost: float = 0.0005,
) -> HedgedLpResult:
    """Run the strategy over a price path sampled at a fixed step dt in years.

    The position is opened at the first price with the given capital. The short
    equals the pool's risky holdings and is reset when it differs from them by
    more than threshold times the initial risky holdings. Fees accrue as
    fee_rate per year on the position value while the price is in range.
    Funding is an annualised rate paid to shorts when positive. Trade cost is a
    fraction of traded notional.
    """
    p = np.asarray(prices, dtype=np.float64)
    if p.ndim != 1 or p.size < 2 or not price_lower < p[0] < price_upper:
        raise ValueError("need a path starting inside the range")
    sa, sb = math.sqrt(price_lower), math.sqrt(price_upper)
    s0 = math.sqrt(p[0])
    unit0, unit1 = amounts_from_liquidity(1.0, s0, sa, sb)
    liq = capital / (unit0 * p[0] + unit1)
    n = p.size - 1
    fund = np.broadcast_to(np.asarray(funding_rate, dtype=np.float64), (n,))

    def holdings(price: float) -> tuple[float, float]:
        return amounts_from_liquidity(liq, math.sqrt(price), sa, sb)

    x0, y0 = holdings(p[0])
    hedge = x0
    fees = hedge_pnl = funding_cost = trading_cost = in_range_value = 0.0
    n_reb = 0
    trading_cost += trade_cost * hedge * p[0]
    ref_size = x0
    for t in range(n):
        xt, yt = holdings(p[t])
        value = xt * p[t] + yt
        if price_lower < p[t] < price_upper:
            fees += fee_rate * value * dt
            in_range_value += value * dt
        funding_cost -= fund[t] * hedge * p[t] * dt
        hedge_pnl += -hedge * (p[t + 1] - p[t])
        target, _ = holdings(p[t + 1])
        if abs(target - hedge) > threshold * ref_size:
            trading_cost += trade_cost * abs(target - hedge) * p[t + 1]
            hedge = target
            n_reb += 1
    x_end, y_end = holdings(p[-1])
    lp_pnl = x_end * p[-1] + y_end - (x0 * p[0] + y0)
    total = lp_pnl + fees + hedge_pnl - funding_cost - trading_cost
    base = total - fees
    break_even = -base / in_range_value if in_range_value > 0 else float("nan")
    return HedgedLpResult(lp_pnl, fees, hedge_pnl, funding_cost, trading_cost, total, break_even, n_reb)
