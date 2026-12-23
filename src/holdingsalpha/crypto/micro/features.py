"""Order book and trade features: order flow imbalance, queue imbalance, microprice and spreads."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


def order_flow_imbalance(bid_px: F64, bid_sz: F64, ask_px: F64, ask_sz: F64) -> F64:
    """Per-update order flow imbalance of Cont, Kukanov and Stoikov (2014).

    Inputs are best bid and ask prices and sizes after each book update. The output
    has one entry per consecutive pair of updates.
    """
    pb0, pb1 = bid_px[:-1], bid_px[1:]
    qb0, qb1 = bid_sz[:-1], bid_sz[1:]
    pa0, pa1 = ask_px[:-1], ask_px[1:]
    qa0, qa1 = ask_sz[:-1], ask_sz[1:]
    bid_part = np.where(pb1 >= pb0, qb1, 0.0) - np.where(pb1 <= pb0, qb0, 0.0)
    ask_part = np.where(pa1 <= pa0, qa1, 0.0) - np.where(pa1 >= pa0, qa0, 0.0)
    return np.asarray(bid_part - ask_part, dtype=np.float64)


def queue_imbalance(bid_sz: F64, ask_sz: F64) -> F64:
    """Best level queue imbalance (bid minus ask) over (bid plus ask), in [-1, 1]."""
    total = bid_sz + ask_sz
    out = np.zeros_like(total, dtype=np.float64)
    np.divide(bid_sz - ask_sz, total, out=out, where=total > 0)
    return out


def microprice(bid_px: F64, bid_sz: F64, ask_px: F64, ask_sz: F64) -> F64:
    """Size weighted mid price: a large bid queue pushes the price toward the ask."""
    total = bid_sz + ask_sz
    mid = (bid_px + ask_px) / 2.0
    out = mid.astype(np.float64).copy()
    np.divide(ask_px * bid_sz + bid_px * ask_sz, total, out=out, where=total > 0)
    return out


def tick_rule_signs(price: F64) -> F64:
    """Trade signs from the tick rule: sign of the price change with zero ticks inheriting the last sign."""
    signs = np.zeros(len(price), dtype=np.float64)
    last = 1.0
    for i in range(1, len(price)):
        d = price[i] - price[i - 1]
        if d != 0:
            last = float(np.sign(d))
        signs[i] = last
    if len(price) > 0:
        signs[0] = signs[1] if len(price) > 1 else 1.0
    return signs


def signed_trade_volume(size: F64, sign: F64) -> F64:
    """Trade size times aggressor sign (+1 buyer initiated, -1 seller initiated)."""
    return np.asarray(size * sign, dtype=np.float64)


def effective_spread(price: F64, sign: F64, mid: F64) -> F64:
    """Effective spread 2 * sign * (price - mid) / mid, as a fraction of the mid."""
    return np.asarray(2.0 * sign * (price - mid) / mid, dtype=np.float64)


def realized_spread(price: F64, sign: F64, mid: F64, mid_later: F64) -> F64:
    """Realized spread 2 * sign * (price - later mid) / mid at the trade time."""
    return np.asarray(2.0 * sign * (price - mid_later) / mid, dtype=np.float64)
