"""Daily event-driven backtest of target weights with costs and a trade latency."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class BacktestResult:
    daily: pl.DataFrame
    turnover: float
    gross_return: float
    net_return: float


def run_backtest(
    weights: pl.DataFrame,
    returns: pl.DataFrame,
    cost_bps: float = 5.0,
    latency_days: int = 1,
) -> BacktestResult:
    """Apply target weights after latency_days and charge cost_bps on traded notional.

    weights: date, security, weight (decided at the close of date).
    returns: date, security, ret (close to close return earned on date).
    A weight set on date d earns the return of the d plus latency_days trading row.
    Positions drift with returns between rebalances only through the stated weights
    so the function reports the simple weight times return model.
    """
    if latency_days < 1:
        raise ValueError("latency_days must be at least 1 so weights never see their own return")
    dates = returns["date"].unique().sort().to_list()
    pos = {d: i for i, d in enumerate(dates)}
    w = weights.with_columns(
        pl.col("date").replace_strict(pos, default=None, return_dtype=pl.Int64).alias("i")
    ).drop_nulls("i")
    w = w.with_columns((pl.col("i") + latency_days).alias("j")).filter(pl.col("j") < len(dates))
    w = w.with_columns(pl.col("j").map_elements(lambda j: dates[j], return_dtype=pl.Date).alias("hold_date"))
    held = w.select(pl.col("hold_date").alias("date"), "security", "weight")
    joined = returns.join(held, on=["date", "security"], how="inner")
    gross = joined.group_by("date").agg((pl.col("weight") * pl.col("ret")).sum().alias("gross")).sort("date")
    wide = held.pivot(on="security", index="date", values="weight").sort("date").fill_null(0.0)
    mat = wide.drop("date").to_numpy()
    trade = np.abs(np.diff(np.vstack([np.zeros((1, mat.shape[1])), mat]), axis=0)).sum(axis=1)
    cost = pl.DataFrame({"date": wide["date"], "turnover": trade}).with_columns(
        (pl.col("turnover") * cost_bps / 1e4).alias("cost")
    )
    daily = gross.join(cost, on="date", how="left").with_columns(
        (pl.col("gross") - pl.col("cost").fill_null(0.0)).alias("net")
    )
    turnover = float(np.mean(daily["turnover"].to_numpy()))
    return BacktestResult(
        daily=daily,
        turnover=turnover,
        gross_return=float(np.sum(daily["gross"].to_numpy())),
        net_return=float(np.sum(daily["net"].to_numpy())),
    )
