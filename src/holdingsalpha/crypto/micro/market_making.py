"""Avellaneda-Stoikov quoting, fill intensity estimation and an event-driven quoter simulation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


def reservation_price(mid: float, inventory: float, gamma: float, sigma: float, time_left: float) -> float:
    """Avellaneda-Stoikov reservation price: the mid shifted against current inventory."""
    return mid - inventory * gamma * sigma**2 * time_left


def optimal_spread(gamma: float, sigma: float, time_left: float, k: float) -> float:
    """Total optimal spread (ask quote minus bid quote) for the finite horizon problem."""
    return gamma * sigma**2 * time_left + (2.0 / gamma) * float(np.log1p(gamma / k))


def optimal_quotes(
    mid: float, inventory: float, gamma: float, sigma: float, time_left: float, k: float
) -> tuple[float, float]:
    """Bid and ask prices centred on the reservation price."""
    r = reservation_price(mid, inventory, gamma, sigma, time_left)
    half = optimal_spread(gamma, sigma, time_left, k) / 2.0
    return r - half, r + half


def infinite_horizon_deltas(inventory: float, gamma: float, sigma: float, a: float, k: float) -> tuple[float, float]:
    """Bid and ask distances from the mid, infinite horizon approximation of Gueant, Lehalle and Fernandez-Tapia."""
    base = float(np.log1p(gamma / k)) / gamma
    c = float(np.sqrt(sigma**2 * gamma / (2.0 * k * a) * (1.0 + gamma / k) ** (1.0 + k / gamma)))
    bid = base + (2.0 * inventory + 1.0) / 2.0 * c
    ask = base + (1.0 - 2.0 * inventory) / 2.0 * c
    return bid, ask


@dataclass(frozen=True)
class FillIntensity:
    """Fitted lambda(delta) = a * exp(-k * delta)."""

    a: float
    k: float

    def rate(self, delta: float) -> float:
        return self.a * float(np.exp(-self.k * delta))


def fit_fill_intensity(delta: F64, filled: NDArray[np.bool_], exposure: F64) -> FillIntensity:
    """Maximum likelihood fit of the fill intensity.

    Each observation is a quote at distance delta that lived for a given exposure time
    and either filled or not. A fill within the exposure has probability 1 - exp(-lambda * tau).
    """

    def nll(x: F64) -> float:
        lam = np.exp(x[0] - np.exp(x[1]) * delta)
        p = -np.expm1(-lam * exposure)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        # the log of the non-fill probability is exactly -lam * tau
        return float(-np.sum(np.where(filled, np.log(p), -lam * exposure)))

    start = np.array([np.log(max(float(np.mean(filled) / np.mean(exposure)), 1e-6)), 0.0])
    res = optimize.minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
    return FillIntensity(a=float(np.exp(res.x[0])), k=float(np.exp(res.x[1])))


Quoter = Callable[[float, float, float], tuple[float, float]]
"""Maps (time, mid, inventory) to (bid distance, ask distance) from the mid, both non-negative."""


def as_quoter(gamma: float, sigma: float, horizon: float, k: float) -> Quoter:
    """Avellaneda-Stoikov quoter returning distances from the current mid."""

    def quote(t: float, mid: float, inventory: float) -> tuple[float, float]:
        bid, ask = optimal_quotes(mid, inventory, gamma, sigma, max(horizon - t, 0.0), k)
        return max(mid - bid, 0.0), max(ask - mid, 0.0)

    return quote


def fixed_quoter(half_spread: float) -> Quoter:
    """Symmetric quoter with a constant half spread."""

    def quote(t: float, mid: float, inventory: float) -> tuple[float, float]:
        return half_spread, half_spread

    return quote


def generate_arrivals(rng: np.random.Generator, horizon: float, a: float, k: float) -> tuple[F64, I64, F64]:
    """Poisson market orders at rate 2a with random side and exponential depth with rate k.

    A quote at distance delta on one side is hit at rate a * exp(-k * delta).
    """
    n = int(rng.poisson(2.0 * a * horizon))
    times = np.sort(rng.uniform(0.0, horizon, n))
    sides = rng.choice(np.array([-1, 1], dtype=np.int64), size=n)
    depths = rng.exponential(1.0 / k, n)
    return times, sides, depths


@dataclass(frozen=True)
class SimResult:
    """Event times and the state after each fill, plus final mark-to-market values."""

    fill_times: F64
    fill_sides: I64  # +1 when the quoter bought, -1 when it sold
    fill_prices: F64
    inventory: F64  # after each fill
    cash: F64  # after each fill
    pnl: F64  # mark to market after each fill
    final_pnl: float
    final_inventory: float


def simulate_quoter(
    grid_times: F64,
    mid: F64,
    arrival_times: F64,
    arrival_sides: I64,
    arrival_depths: F64,
    quoter: Quoter,
    size: float = 1.0,
) -> SimResult:
    """Run a quoter against a mid path and a list of market orders.

    A market sell (side -1) with depth d fills the bid if d reaches the bid distance and
    a market buy (side +1) fills the ask in the same way. Quotes are refreshed at every
    arrival from the latest mid on the grid. The quoter trades at its quoted price.
    """
    inv = 0.0
    cash = 0.0
    ft: list[float] = []
    fs: list[int] = []
    fp: list[float] = []
    fi: list[float] = []
    fc: list[float] = []
    fm: list[float] = []
    for t, side, depth in zip(arrival_times, arrival_sides, arrival_depths, strict=True):
        idx = max(int(np.searchsorted(grid_times, t, side="right")) - 1, 0)
        m = float(mid[idx])
        bid_d, ask_d = quoter(float(t), m, inv)
        if side < 0 and depth >= bid_d:
            price = m - bid_d
            inv += size
            cash -= price * size
            ft.append(float(t))
            fs.append(1)
            fp.append(price)
        elif side > 0 and depth >= ask_d:
            price = m + ask_d
            inv -= size
            cash += price * size
            ft.append(float(t))
            fs.append(-1)
            fp.append(price)
        else:
            continue
        fi.append(inv)
        fc.append(cash)
        fm.append(cash + inv * m)
    final_mid = float(mid[-1])
    return SimResult(
        fill_times=np.array(ft, dtype=np.float64),
        fill_sides=np.array(fs, dtype=np.int64),
        fill_prices=np.array(fp, dtype=np.float64),
        inventory=np.array(fi, dtype=np.float64),
        cash=np.array(fc, dtype=np.float64),
        pnl=np.array(fm, dtype=np.float64),
        final_pnl=cash + inv * final_mid,
        final_inventory=inv,
    )
