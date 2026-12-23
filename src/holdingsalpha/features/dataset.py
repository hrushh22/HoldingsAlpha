"""Stock by quarter feature table from the warehouse parquet files."""

from __future__ import annotations

import glob
from pathlib import Path

import polars as pl

from holdingsalpha.features.holdings import (
    breadth_change,
    conviction_net_buying,
    crowding,
    quarterly_changes,
)
from holdingsalpha.features.panel import build_panel

MIN_FUNDS_PER_QUARTER = 1000


def load_table(warehouse: Path, table: str) -> pl.DataFrame:
    """Concatenate the per quarter parquet files of one warehouse table."""
    files = sorted(glob.glob(str(warehouse / f"*_{table}.parquet")))
    return pl.concat([pl.read_parquet(f) for f in files])


def build_features(filings: pl.DataFrame, positions: pl.DataFrame) -> pl.DataFrame:
    """One row per CUSIP and quarter end with holdings signals and the held value.

    Columns are cusip, period, available_from, breadth_change, conviction_net_buying,
    n_holders, hhi and held_value. available_from is the latest filing time behind the row.
    """
    panel = build_panel(filings, positions, min_funds=MIN_FUNDS_PER_QUARTER)
    ch = quarterly_changes(panel)
    assets = panel.group_by("fund", "period").agg(pl.col("value").sum().alias("assets"))
    held = ch.group_by("security", "period").agg(pl.col("value").sum().alias("held_value"))
    return (
        breadth_change(ch)
        .join(conviction_net_buying(ch, assets).drop("available_from"), on=["security", "period"], how="inner")
        .join(crowding(ch).drop("available_from"), on=["security", "period"], how="inner")
        .join(held, on=["security", "period"], how="inner")
        .rename({"security": "cusip"})
        .select(
            "cusip",
            "period",
            "available_from",
            "breadth_change",
            "conviction_net_buying",
            "n_holders",
            "hhi",
            "held_value",
        )
    )
