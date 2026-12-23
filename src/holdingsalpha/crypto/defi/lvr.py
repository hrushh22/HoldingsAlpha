"""Loss versus rebalancing for automated market maker liquidity providers.

Follows Milionis, Moallemi, Roughgarden and Zhang (2022). Prices are in units
of the numeraire per unit of the risky asset and sigma is an annualised
volatility of the reference price, so rates are per year.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]


def lvr_rate(sigma: float, price: float, risky_slope: float) -> float:
    """Instantaneous LVR rate sigma^2 / 2 * P^2 * |x'(P)|."""
    return 0.5 * sigma * sigma * price * price * abs(risky_slope)


def lvr_rate_constant_product(sigma: float, pool_value: float) -> float:
    """Closed form sigma^2 * V / 8 for a constant product pool of value V."""
    return sigma * sigma * pool_value / 8.0


def lvr_rate_concentrated(
    sigma: float, liquidity: float, price: float, price_lower: float, price_upper: float
) -> float:
    """LVR rate of a range position: sigma^2 * L * sqrt(P) / 4 inside the range.

    Outside the range the position holds no risky asset exposure that
    changes with price so the rate is zero.
    """
    if not price_lower < price_upper:
        raise ValueError("price_lower must be below price_upper")
    if not price_lower < price < price_upper:
        return 0.0
    return 0.25 * sigma * sigma * liquidity * math.sqrt(price)


def expected_lvr_constant_product(liquidity: float, price0: float, sigma: float, horizon: float) -> float:
    """Expected LVR over a horizon for a pool tracking a driftless geometric path.

    With V_t = 2 L sqrt(P_t) and E sqrt(P_t) = sqrt(P_0) exp(-sigma^2 t / 8)
    the integral of sigma^2 E[V_t] / 8 is 2 L sqrt(P_0) (1 - exp(-sigma^2 T / 8)).
    """
    return 2.0 * liquidity * math.sqrt(price0) * (1.0 - math.exp(-sigma * sigma * horizon / 8.0))


def realised_lvr_per_block(risky: FloatArray, numeraire: FloatArray, ref_price: FloatArray) -> FloatArray:
    """Rebalancing PnL of the arbitrageur block by block.

    Inputs hold the pool reserves after each block (length n + 1 with the
    initial state first) and the reference price at the same times. The value
    for block t is -(dx_t * p_t + dy_t) where dx and dy are the reserve changes.
    Reserves must exclude fees so the sum is the LVR before fee income.
    """
    x = np.asarray(risky, dtype=np.float64)
    y = np.asarray(numeraire, dtype=np.float64)
    p = np.asarray(ref_price, dtype=np.float64)
    if not x.shape == y.shape == p.shape or x.ndim != 1 or x.size < 2:
        raise ValueError("inputs must be equal length one dimensional arrays of length 2 or more")
    out: FloatArray = -(np.diff(x) * p[1:] + np.diff(y))
    return out


def realised_lvr(risky: FloatArray, numeraire: FloatArray, ref_price: FloatArray) -> float:
    """Sum of realised_lvr_per_block."""
    return float(realised_lvr_per_block(risky, numeraire, ref_price).sum())


@dataclass(frozen=True)
class LpPnl:
    """LP PnL split. total = hold + rebalancing - lvr + fees."""

    hold: float
    rebalancing: float
    lvr: float
    fees: float
    total: float


def lp_pnl_decomposition(
    risky: FloatArray,
    numeraire: FloatArray,
    ref_price: FloatArray,
    fees: float = 0.0,
) -> LpPnl:
    """Decompose LP PnL into hold benchmark, rebalancing gain, LVR and fees.

    The pool value change over a block is x_{t-1} * dp_t - LVR_t, which is
    exact. The hold benchmark keeps the initial inventory. The rebalancing term
    is the delta hedged gain of the changing inventory over the hold portfolio.
    """
    x = np.asarray(risky, dtype=np.float64)
    y = np.asarray(numeraire, dtype=np.float64)
    p = np.asarray(ref_price, dtype=np.float64)
    lvr = realised_lvr(x, y, p)
    delta_pnl = float(np.sum(x[:-1] * np.diff(p)))
    hold = float(x[0] * (p[-1] - p[0]))
    total = float(x[-1] * p[-1] + y[-1] - x[0] * p[0] - y[0]) + fees
    return LpPnl(hold, delta_pnl - hold, lvr, fees, total)


def price_move_std(sigma: float, block_time: float) -> float:
    """Standard deviation of the log price move in one block, sigma * sqrt(dt).

    Block time is in years. The move per block grows with the square root of
    block time while LVR per unit time stays constant without fees.
    """
    return sigma * math.sqrt(block_time)


def estimate_sigma(log_returns: FloatArray, block_time: float) -> float:
    """Annualised volatility from block log returns taken at a fixed block time."""
    r = np.asarray(log_returns, dtype=np.float64)
    return float(np.sqrt(np.var(r, ddof=1) / block_time))


def arbitrage_probability(sigma: float, block_time: float, fee: float) -> float:
    """Chance that a block's price move exceeds the fee band.

    With a driftless log price move of standard deviation sigma * sqrt(dt) and
    a no trade band of half width -log(1 - fee) the probability is
    2 * (1 - Phi(band / (sigma * sqrt(dt)))). It rises toward one as blocks get longer.
    """
    band = -math.log1p(-fee)
    return float(2.0 * (1.0 - norm.cdf(band / price_move_std(sigma, block_time))))
