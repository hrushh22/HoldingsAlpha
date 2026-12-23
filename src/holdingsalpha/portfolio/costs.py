"""Spread estimators, a square-root impact model and net return accounting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

_K = 3.0 - 2.0 * np.sqrt(2.0)


def corwin_schultz(high: Array, low: Array, floor_at_zero: bool = True) -> Array:
    """Corwin-Schultz (2012) two-day high-low spread estimate. Output has length T-1."""
    hl = np.log(high / low) ** 2
    beta = hl[:-1] + hl[1:]
    h2 = np.maximum(high[:-1], high[1:])
    l2 = np.minimum(low[:-1], low[1:])
    gamma = np.log(h2 / l2) ** 2
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return np.asarray(np.maximum(spread, 0.0) if floor_at_zero else spread, dtype=np.float64)


def abdi_ranaldo(high: Array, low: Array, close: Array, window: int = 20) -> Array:
    """Abdi-Ranaldo (2017) close-high-low spread over a rolling window. Leading values are NaN."""
    eta = (np.log(high) + np.log(low)) / 2.0
    c = np.log(close)
    prod = (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    out = np.full(prod.shape[0], np.nan)
    for i in range(window - 1, prod.shape[0]):
        m = prod[i - window + 1 : i + 1].mean()
        out[i] = 2.0 * np.sqrt(max(m, 0.0))
    return out


def trade_cost(
    trade: Array, spread: Array | float, sigma: Array | float, adv: Array | float, eta: float = 0.5
) -> Array:
    """Cost of a trade: spread/2 * |trade| + eta * sigma * sqrt(|trade| / ADV) * |trade|.

    Trade and ADV share a unit (for example dollars). The result is in the same unit.
    """
    a = np.abs(trade)
    return np.asarray(spread / 2.0 * a + eta * sigma * np.sqrt(a / adv) * a, dtype=np.float64)


@dataclass(frozen=True)
class NetReturns:
    gross: Array
    cost: Array
    net: Array
    turnover: Array


def net_returns(
    weights: Array,
    returns: Array,
    spread: Array | float,
    sigma: Array | float,
    adv: Array | float,
    capital: float,
    eta: float = 0.5,
) -> NetReturns:
    """Gross and net portfolio returns from a T by N weight path.

    Weights in row t are held over the returns in row t and are traded to from row t-1
    (zeros before the first row). Costs are expressed as a fraction of capital.
    """
    prev = np.vstack([np.zeros((1, weights.shape[1])), weights[:-1]])
    delta = weights - prev
    gross = np.sum(weights * returns, axis=1)
    dollars = delta * capital
    cost = trade_cost(dollars, spread, sigma, adv, eta).sum(axis=1) / capital
    return NetReturns(gross=gross, cost=cost, net=gross - cost, turnover=np.abs(delta).sum(axis=1))
