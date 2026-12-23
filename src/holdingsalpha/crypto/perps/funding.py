"""Funding rate series from several venues: settlement alignment, annualisation and dispersion.

Frames have columns venue, symbol, ts_ms and funding_rate. The rate is the fraction paid per settlement.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

F64 = NDArray[np.float64]
HOUR_MS = 3_600_000
DEFAULT_INTERVAL_MS: dict[str, int] = {
    "binance": 8 * HOUR_MS,
    "bybit": 8 * HOUR_MS,
    "okx": 8 * HOUR_MS,
    "deribit": 8 * HOUR_MS,
    "hyperliquid": HOUR_MS,
}
SNAP_MS = 60_000
YEAR_HOURS = 24 * 365


def interval_ms(venue: str, overrides: dict[str, int] | None = None) -> int:
    """Settlement interval of a venue in milliseconds."""
    table = {**DEFAULT_INTERVAL_MS, **(overrides or {})}
    if venue not in table:
        raise KeyError(f"unknown venue {venue}")
    return table[venue]


def parse_funding(df: pl.DataFrame) -> pl.DataFrame:
    """Cast columns to the expected types, drop null rates and sort."""
    out = df.select(
        pl.col("venue").cast(pl.Utf8),
        pl.col("symbol").cast(pl.Utf8),
        pl.col("ts_ms").cast(pl.Int64),
        pl.col("funding_rate").cast(pl.Float64),
    )
    return out.drop_nulls().sort(["venue", "symbol", "ts_ms"])


def align_to_settlements(df: pl.DataFrame, overrides: dict[str, int] | None = None) -> pl.DataFrame:
    """Snap timestamps to each venue's settlement grid.

    Timestamps are rounded to the nearest minute first so small publishing delays do
    not move a settlement to the next interval. Within a venue and symbol, repeats of
    the same settlement keep the last value.
    """
    parts: list[pl.DataFrame] = []
    for venue in df["venue"].unique().to_list():
        step = interval_ms(venue, overrides)
        sub = df.filter(pl.col("venue") == venue)
        snapped = (pl.col("ts_ms") + SNAP_MS // 2) // SNAP_MS * SNAP_MS
        grid = ((snapped + step // 2) // step) * step
        parts.append(sub.with_columns(grid.alias("ts_ms")))
    out = pl.concat(parts) if parts else df
    return out.sort(["venue", "symbol", "ts_ms"]).unique(
        subset=["venue", "symbol", "ts_ms"], keep="last", maintain_order=True
    )


def annualise(rate: F64, interval_hours: float, compound: bool = False) -> F64:
    """Annualised funding rate from per settlement rates. Simple by default and compounded on request."""
    periods = YEAR_HOURS / interval_hours
    if compound:
        return np.asarray((1.0 + rate) ** periods - 1.0, dtype=np.float64)
    return np.asarray(rate * periods, dtype=np.float64)


def add_annualised(df: pl.DataFrame, overrides: dict[str, int] | None = None, compound: bool = False) -> pl.DataFrame:
    """Add an annualised_funding column using each venue's interval."""
    hours = pl.col("venue").replace_strict(
        {v: interval_ms(v, overrides) / HOUR_MS for v in df["venue"].unique().to_list()}, return_dtype=pl.Float64
    )
    periods = YEAR_HOURS / hours
    expr = (1.0 + pl.col("funding_rate")) ** periods - 1.0 if compound else pl.col("funding_rate") * periods
    return df.with_columns(expr.alias("annualised_funding"))


def to_common_grid(df: pl.DataFrame, grid_ms: int = 8 * HOUR_MS) -> pl.DataFrame:
    """Sum funding paid inside each grid window so venues with different intervals can be compared.

    A settlement at time t belongs to the window that ends at the first grid point at or after t.
    """
    snapped = (pl.col("ts_ms") + SNAP_MS // 2) // SNAP_MS * SNAP_MS
    bucket = -((-snapped) // grid_ms) * grid_ms
    return (
        df.with_columns(bucket.alias("ts_ms"))
        .group_by(["venue", "symbol", "ts_ms"])
        .agg(pl.col("funding_rate").sum())
        .sort(["venue", "symbol", "ts_ms"])
    )


def funding_dispersion(df: pl.DataFrame, grid_ms: int = 8 * HOUR_MS) -> pl.DataFrame:
    """Cross-venue dispersion per symbol and grid time: venue count, mean, standard deviation and range.

    Rows with fewer than two venues are dropped.
    """
    grid = to_common_grid(df, grid_ms)
    return (
        grid.group_by(["symbol", "ts_ms"])
        .agg(
            pl.col("funding_rate").len().alias("n_venues"),
            pl.col("funding_rate").mean().alias("mean"),
            pl.col("funding_rate").std(ddof=1).alias("std"),
            (pl.col("funding_rate").max() - pl.col("funding_rate").min()).alias("range"),
        )
        .filter(pl.col("n_venues") >= 2)
        .sort(["symbol", "ts_ms"])
    )
