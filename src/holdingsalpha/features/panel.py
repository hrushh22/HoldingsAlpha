"""Build the fund by security by quarter panel from warehouse filings and positions."""

from __future__ import annotations

import polars as pl

from holdingsalpha.warehouse.asof import with_available_from


def build_panel(filings: pl.DataFrame, positions: pl.DataFrame, min_funds: int = 0) -> pl.DataFrame:
    """One row per fund, security and calendar quarter.

    Only share counted positions are kept. A fund reporting several months of a quarter
    contributes its latest report. Amendments replace the original for the same period.
    Quarters with fewer than min_funds reporting funds are dropped. They are late filings.
    The availability time comes from the filing and falls back to the filing date.
    """
    filed = with_available_from(filings.filter(pl.col("series_id").is_not_null()))
    filed = filed.with_columns(
        pl.date(pl.col("report_period").dt.year(), ((pl.col("report_period").dt.month() + 2) // 3) * 3, 1)
        .dt.month_end()
        .alias("period")
    )
    latest = (
        filed.sort("report_period", "filing_date", "accession")
        .group_by("series_id", "period")
        .agg(pl.col("accession").last(), pl.col("available_from").last())
    )
    pos = positions.filter((pl.col("units") == "NS") & pl.col("cusip").is_not_null() & (pl.col("balance") > 0))
    out = (
        pos.join(latest.select("accession", "period", "available_from"), on="accession", how="inner")
        .group_by("series_id", "cusip", "period", "available_from")
        .agg(pl.col("balance").sum().alias("shares"), pl.col("value_usd").sum().alias("value"))
        .rename({"series_id": "fund", "cusip": "security"})
    )
    if min_funds:
        sizes = out.group_by("period").agg(pl.col("fund").n_unique().alias("_n"))
        keep = sizes.filter(pl.col("_n") >= min_funds)["period"]
        out = out.filter(pl.col("period").is_in(keep.to_list()))
    return out.select("fund", "security", "period", "shares", "value", "available_from").sort(
        "period", "fund", "security"
    )
