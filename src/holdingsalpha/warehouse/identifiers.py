"""Point-in-time CUSIP to ticker map and ticker reuse detection.

The input is a frame of observations with columns `cusip`, `ticker` and `date`, each row
saying that the pair was seen on that date. A mapping is only used from the first date
it was observed. Tickers change when a company renames and get reused after a delisting.
"""

from __future__ import annotations

import polars as pl

from holdingsalpha.warehouse.asof import sorted_inputs


def _clean(obs: pl.DataFrame) -> pl.DataFrame:
    return (
        obs.select(
            pl.col("cusip").str.strip_chars().str.to_uppercase(),
            pl.col("ticker").str.strip_chars().str.to_uppercase(),
            pl.col("date"),
        )
        .drop_nulls()
        .filter((pl.col("cusip") != "") & (pl.col("ticker") != ""))
    )


def detect_changes(obs: pl.DataFrame) -> pl.DataFrame:
    """Rows where a CUSIP appears under a different ticker than at its previous observation."""
    ordered = _clean(obs).sort("cusip", "date", "ticker")
    return (
        ordered.with_columns(pl.col("ticker").shift(1).over("cusip").alias("previous_ticker"))
        .filter(pl.col("previous_ticker").is_not_null() & (pl.col("previous_ticker") != pl.col("ticker")))
        .select("cusip", "date", "previous_ticker", pl.col("ticker").alias("new_ticker"))
    )


def build_cusip_ticker_map(obs: pl.DataFrame) -> pl.DataFrame:
    """Collapse observations into validity intervals per CUSIP.

    `valid_from` is the first date the ticker was seen for the CUSIP. `valid_to` is the
    first date of the next ticker for that CUSIP (exclusive) and is null for the current one.
    `security_key` equals the ticker unless the ticker is reused by several CUSIPs. In that
    case it is `TICKER#CUSIP` so that histories of different companies never merge.
    """
    ordered = _clean(obs).sort("cusip", "date", "ticker")
    changed = ordered.with_columns(
        (pl.col("ticker") != pl.col("ticker").shift(1).over("cusip")).fill_null(True).alias("_new")
    ).filter(pl.col("_new"))
    intervals = changed.select(
        "cusip",
        "ticker",
        pl.col("date").alias("valid_from"),
        pl.col("date").shift(-1).over("cusip").alias("valid_to"),
    )
    reused = intervals.group_by("ticker").agg(pl.col("cusip").n_unique().alias("_n")).filter(pl.col("_n") > 1)
    return (
        intervals.join(reused, on="ticker", how="left")
        .with_columns(
            pl.when(pl.col("_n").is_not_null())
            .then(pl.col("ticker") + pl.lit("#") + pl.col("cusip"))
            .otherwise(pl.col("ticker"))
            .alias("security_key")
        )
        .drop("_n")
        .sort("cusip", "valid_from")
    )


def lookup_ticker(mapping: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    """Add `ticker` and `security_key` to queries with `cusip` and `date`, using only past observations.

    A query on the date of the first observation sees it, a query before sees nothing.
    Queries after `valid_to` of the last known interval still get the latest ticker
    because a missing observation is not evidence of a change.
    """
    keyed = mapping.select("cusip", "ticker", "security_key", pl.col("valid_from").alias("_vf")).sort("_vf")
    with sorted_inputs():
        out = queries.sort("date").join_asof(keyed, left_on="date", right_on="_vf", by="cusip", strategy="backward")
    return out.drop("_vf")


def detect_ticker_reuse(mapping: pl.DataFrame) -> pl.DataFrame:
    """Tickers that belong to more than one CUSIP over time, with the intervals of each.

    Output columns are `ticker`, `cusip`, `first_seen`, `last_change` and `overlaps`.
    `overlaps` is true when two CUSIPs held the ticker at the same time (a data conflict
    rather than a clean handover).
    """
    per = (
        mapping.group_by("ticker", "cusip")
        .agg(
            pl.col("valid_from").min().alias("first_seen"),
            pl.col("valid_to").max().alias("last_change"),
            pl.col("valid_to").is_null().any().alias("_open"),
        )
        .with_columns(pl.when(pl.col("_open")).then(None).otherwise(pl.col("last_change")).alias("last_change"))
        .drop("_open")
    )
    multi = per.group_by("ticker").agg(pl.len().alias("_n")).filter(pl.col("_n") > 1)
    per = per.join(multi, on="ticker").drop("_n").sort("ticker", "first_seen")
    ranked = per.with_columns(
        pl.col("last_change").shift(1).over("ticker").alias("_prev_end"),
        pl.int_range(pl.len()).over("ticker").alias("_rank"),
    )
    # A later holder overlaps when the earlier holder had not left before it appeared.
    flagged = ranked.with_columns(
        ((pl.col("_rank") > 0) & (pl.col("_prev_end").is_null() | (pl.col("_prev_end") > pl.col("first_seen")))).alias(
            "_o"
        )
    )
    flag = flagged.group_by("ticker").agg(pl.col("_o").any().alias("overlaps"))
    return per.join(flag, on="ticker").sort("ticker", "first_seen")
