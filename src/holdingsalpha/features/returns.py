"""Quarter end prices and the past and forward returns used to pair signals with outcomes."""

from __future__ import annotations

from datetime import date

import polars as pl


def quarter_index(col: str) -> pl.Expr:
    """Integer that increases by one per calendar quarter."""
    return pl.col(col).dt.year() * 4 + (pl.col(col).dt.month() - 1) // 3


def quarter_end_prices(prices: pl.DataFrame, quarter_ends: list[date], tolerance: str = "7d") -> pl.DataFrame:
    """Last close on or before each quarter end within the tolerance. Needs ticker, date and close."""
    grid = pl.DataFrame({"ticker": prices["ticker"].unique()}).join(pl.DataFrame({"period": quarter_ends}), how="cross")
    out = grid.sort("period").join_asof(
        prices.sort("date"), left_on="period", right_on="date", by="ticker", strategy="backward", tolerance=tolerance
    )
    return out.drop_nulls("close").select("ticker", "period", "close").with_columns(quarter_index("period").alias("qi"))


def add_returns(qe: pl.DataFrame) -> pl.DataFrame:
    """Per ticker and quarter t: target is the return from t+1 to t+2, rev is t-1 to t, mom is t-4 to t-1.

    The target starts one full quarter after the signal date so it begins after filings are public.
    """
    p = qe.select("ticker", "qi", "close")

    def at(offset: int, name: str) -> pl.DataFrame:
        """Price of quarter t+offset, placed on the row of quarter t."""
        return p.with_columns((pl.col("qi") - offset).alias("qi")).rename({"close": name})

    base = p.rename({"close": "p0"})
    for offset, name in ((-1, "p_m1"), (1, "p_p1"), (2, "p_p2"), (-4, "p_m4")):
        base = base.join(at(offset, name), on=["ticker", "qi"], how="left")
    return base.with_columns(
        (pl.col("p_p2") / pl.col("p_p1") - 1).alias("target"),
        (pl.col("p0") / pl.col("p_m1") - 1).alias("rev"),
        (pl.col("p_m1") / pl.col("p_m4") - 1).alias("mom"),
    ).select("ticker", "qi", "target", "rev", "mom")
