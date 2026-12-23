"""Delta-neutral funding carry backtest with fees, borrow cost, margin and liquidation.

Long carry holds spot long and perp short and earns funding when it is positive.
Reverse carry holds spot short (borrowed) and perp long and earns funding when it is negative.
Funding is paid on the position held before the settlement and the entry signal reads the
funding printed at that settlement, so no decision uses information from the future.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]
DAY_MS = 86_400_000
YEAR_MS = 365 * DAY_MS


@dataclass(frozen=True)
class VenueData:
    """Bars of one venue. funding is NaN on bars without a settlement."""

    venue: str
    ts_ms: I64
    spot: F64
    perp: F64
    funding: F64
    interval_hours: float = 8.0


@dataclass(frozen=True)
class CarryParams:
    """Strategy and cost settings. Thresholds are annualised funding rates."""

    capital: float = 1_000_000.0
    entry_threshold: float = 0.10
    exit_threshold: float = 0.02
    allow_reverse: bool = False
    taker_fee_bps: float = 5.0
    borrow_apr: float = 0.05
    leverage: float = 3.0
    maintenance_margin: float = 0.005
    position_limit: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CarryResult:
    """Daily PnL in quote currency and the trade log."""

    daily: pl.DataFrame
    trades: pl.DataFrame


def _notional(capital: float, p: CarryParams, venue: str) -> float:
    n = capital / (1.0 + 1.0 / p.leverage)
    limit: float = p.position_limit.get(venue, float("inf"))
    return min(n, limit)


def _run_venue(d: VenueData, p: CarryParams, capital: float) -> tuple[F64, list[dict[str, object]]]:
    n = len(d.ts_ms)
    pnl = np.zeros(n)
    trades: list[dict[str, object]] = []
    fee = p.taker_fee_bps / 1e4
    side = 0  # +1 long carry, -1 reverse carry
    units = 0.0
    margin = 0.0

    def close(i: int, reason: str) -> float:
        nonlocal side, units, margin
        cost = float(2.0 * units * d.spot[i] * fee)
        trades.append(
            {
                "ts_ms": int(d.ts_ms[i]),
                "venue": d.venue,
                "action": reason,
                "side": side,
                "notional": units * d.spot[i],
                "fee": cost,
            }
        )
        side, units, margin = 0, 0.0, 0.0
        return cost

    for i in range(1, n):
        if side != 0:
            dt_years = (d.ts_ms[i] - d.ts_ms[i - 1]) / YEAR_MS
            dspot = d.spot[i] - d.spot[i - 1]
            dperp = d.perp[i] - d.perp[i - 1]
            perp_pnl = -side * units * dperp
            spot_pnl = side * units * dspot
            fund = 0.0
            if not np.isnan(d.funding[i]):
                fund = side * units * d.perp[i] * d.funding[i]  # shorts receive positive funding
            borrow = units * d.spot[i] * p.borrow_apr * dt_years if side < 0 else 0.0
            pnl[i] += spot_pnl + perp_pnl + fund - borrow
            margin += perp_pnl + fund
            if margin < p.maintenance_margin * units * d.perp[i]:
                pnl[i] -= close(i, "liquidation")
                continue
        f = d.funding[i]
        if np.isnan(f):
            continue
        ann = f * (24 * 365 / d.interval_hours)
        if side == 0:
            want = 1 if ann > p.entry_threshold else (-1 if p.allow_reverse and ann < -p.entry_threshold else 0)
            notional = _notional(capital, p, d.venue)
            if want != 0 and notional > 0:
                side = want
                units = notional / d.spot[i]
                margin = notional / p.leverage
                cost = 2.0 * notional * fee
                pnl[i] -= cost
                trades.append(
                    {
                        "ts_ms": int(d.ts_ms[i]),
                        "venue": d.venue,
                        "action": "entry",
                        "side": side,
                        "notional": notional,
                        "fee": cost,
                    }
                )
        elif (side > 0 and ann < p.exit_threshold) or (side < 0 and ann > -p.exit_threshold):
            pnl[i] -= close(i, "exit")
    return pnl, trades


def run_carry(venues: list[VenueData], params: CarryParams) -> CarryResult:
    """Run the strategy on each venue with an equal share of capital and sum the daily PnL.

    All venues must share the same bar timestamps.
    """
    ts = venues[0].ts_ms
    total = np.zeros(len(ts))
    all_trades: list[dict[str, object]] = []
    share = params.capital / len(venues)
    for d in venues:
        if not np.array_equal(d.ts_ms, ts):
            raise ValueError("venues must share bar timestamps")
        pnl, trades = _run_venue(d, params, share)
        total += pnl
        all_trades.extend(trades)
    daily = (
        pl.DataFrame({"day_ms": ts // DAY_MS * DAY_MS, "pnl": total})
        .group_by("day_ms", maintain_order=True)
        .agg(pl.col("pnl").sum())
    )
    schema = {
        "ts_ms": pl.Int64,
        "venue": pl.Utf8,
        "action": pl.Utf8,
        "side": pl.Int64,
        "notional": pl.Float64,
        "fee": pl.Float64,
    }
    trade_df = pl.DataFrame(all_trades, schema=schema).sort("ts_ms")
    return CarryResult(daily=daily, trades=trade_df)
