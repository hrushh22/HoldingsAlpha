"""Hedging PnL of a short call and the Black-Scholes delta and no-trade band benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from holdingsalpha.crypto.options import black76

Array = NDArray[np.float64]


@dataclass(frozen=True)
class HedgeResult:
    pnl: Array
    turnover: Array
    cost: Array


def hedge_pnl(S: Array, pos: Array, K: float, premium: float, cost: float) -> HedgeResult:
    """Short one call, hold pos[:, t] units over (t, t+1], start flat and unwind at expiry.

    PnL = premium + sum pos (S_{t+1} - S_t) - cost sum |trade| S - (S_T - K)^+.
    """
    n = pos.shape[1]
    trades = np.diff(np.concatenate([np.zeros((pos.shape[0], 1)), pos, np.zeros((pos.shape[0], 1))], axis=1), axis=1)
    gains = np.sum(pos * np.diff(S[:, : n + 1], axis=1), axis=1)
    c = cost * np.sum(np.abs(trades) * S[:, : n + 1], axis=1)
    payoff = np.maximum(S[:, n] - K, 0.0)
    return HedgeResult(premium + gains - c - payoff, np.sum(np.abs(trades), axis=1), c)


def time_to_expiry(n_steps: int, dt: float) -> Array:
    return np.asarray((n_steps - np.arange(n_steps)) * dt, dtype=np.float64)


def bs_delta_positions(S: Array, K: float, sigma: float, dt: float) -> Array:
    """Black-Scholes call delta at each hedge date before expiry."""
    n = S.shape[1] - 1
    tau = time_to_expiry(n, dt)[None, :]
    return black76.delta(S[:, :n], K, tau, sigma, True)


def band_positions(S: Array, K: float, sigma: float, dt: float, cost: float, scale: float) -> Array:
    """Whalley-Wilmott band delta +- scale (cost S Gamma^2)^(1/3). Trade to the nearest edge only when outside."""
    n = S.shape[1] - 1
    tau = time_to_expiry(n, dt)[None, :]
    d = black76.delta(S[:, :n], K, tau, sigma, True)
    g = black76.gamma(S[:, :n], K, tau, sigma)
    h = scale * np.cbrt(cost * S[:, :n] * g * g)
    pos = np.empty_like(d)
    cur = np.zeros(S.shape[0])
    for t in range(n):
        cur = np.clip(cur, d[:, t] - h[:, t], d[:, t] + h[:, t])
        pos[:, t] = cur
    return pos
