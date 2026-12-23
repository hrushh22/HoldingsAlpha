"""Delta-hedged option PnL on a discrete hedge schedule with Greek attribution and trading costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from holdingsalpha.crypto.options import black76

Array = NDArray[np.float64]


@dataclass(frozen=True)
class HedgedPnL:
    """Per step attribution plus cost totals. Quantity is signed so a short option has negative quantity."""

    theta: Array
    gamma: Array
    vega: Array
    residual: Array
    hedge_position: Array
    entry_cost: float
    exit_cost: float
    hedge_cost: float

    @property
    def gross(self) -> float:
        return float(np.sum(self.theta + self.gamma + self.vega + self.residual))

    @property
    def net(self) -> float:
        return self.gross - self.entry_cost - self.exit_cost - self.hedge_cost


def delta_hedged_pnl(
    times: ArrayLike,
    spot: ArrayLike,
    iv: ArrayLike,
    strike: float,
    expiry: float,
    is_call: bool,
    quantity: float = 1.0,
    hedge_cost_rate: float = 0.0,
    option_half_spread: float = 0.0,
) -> HedgedPnL:
    """PnL of an option re-hedged at every time in times with the underlying (zero rates).

    times are years since the start and expiry is on the same clock. The option is marked with Black-76 at
    the iv path. hedge_cost_rate is the fee as a fraction of traded notional. option_half_spread is a fraction
    of the option price paid at entry and again at exit unless the position runs to expiry.
    """
    t = np.asarray(times, dtype=np.float64)
    s = np.asarray(spot, dtype=np.float64)
    sig = np.asarray(iv, dtype=np.float64)
    tau = np.maximum(expiry - t, 0.0)
    value = black76.price(s, strike, tau, sig, is_call)

    s0, tau0, sig0 = s[:-1], tau[:-1], sig[:-1]
    d = black76.delta(s0, strike, tau0, sig0, is_call)
    gam = black76.gamma(s0, strike, tau0, sig0)
    veg = black76.vega(s0, strike, tau0, sig0)
    the = black76.theta(s0, strike, tau0, sig0, is_call)

    dt, ds, dsig = np.diff(t), np.diff(s), np.diff(sig)
    hedge = -quantity * d
    gross_step = quantity * np.diff(value) + hedge * ds
    theta_part = quantity * the * dt
    gamma_part = 0.5 * quantity * gam * ds**2
    vega_part = quantity * veg * dsig
    residual = gross_step - theta_part - gamma_part - vega_part

    trades = np.abs(np.diff(np.concatenate([[0.0], hedge, [0.0]])))
    hedge_cost = hedge_cost_rate * float(np.sum(trades * s))
    entry = option_half_spread * abs(quantity) * float(value[0])
    exit_ = option_half_spread * abs(quantity) * float(value[-1]) if t[-1] < expiry - 1e-12 else 0.0
    return HedgedPnL(theta_part, gamma_part, vega_part, residual, hedge, entry, exit_, hedge_cost)
