"""Stock level features from fund holdings.

Input panels use the columns fund, security, period, shares, value and available_from.
Every output row carries available_from as the latest filing time of its inputs so
the as-of join in the warehouse can place it safely.
"""

from __future__ import annotations

import polars as pl

KEY = ["fund", "security"]


def quarterly_changes(panel: pl.DataFrame) -> pl.DataFrame:
    """Per fund and security change in shares from the previous reported period.

    A security missing in a later period of a fund that reported counts as an exit
    with zero shares. A first appearance counts as an entry from zero.
    """
    periods = panel.select("fund", "period").unique().sort("fund", "period")
    periods = periods.with_columns(pl.col("period").shift(1).over("fund").alias("prev_period"))
    secs = panel.select("fund", "security").unique()
    grid = periods.join(secs, on="fund")
    cur = panel.select("fund", "security", "period", "shares", "value", "available_from")
    prev = panel.select(
        "fund",
        "security",
        pl.col("period").alias("prev_period"),
        pl.col("shares").alias("prev_shares"),
        pl.col("value").alias("prev_value"),
    )
    out = (
        grid.join(cur, on=["fund", "security", "period"], how="left")
        .join(prev, on=["fund", "security", "prev_period"], how="left")
        .filter(pl.col("prev_period").is_not_null())
        .with_columns(
            pl.col("shares").fill_null(0.0),
            pl.col("value").fill_null(0.0),
            pl.col("prev_shares").fill_null(0.0),
            pl.col("prev_value").fill_null(0.0),
        )
        .filter((pl.col("shares") > 0) | (pl.col("prev_shares") > 0))
    )
    avail = panel.group_by("fund", "period").agg(pl.col("available_from").max().alias("avail"))
    out = out.join(avail, on=["fund", "period"], how="left").with_columns(pl.col("avail").alias("available_from"))
    return (
        out.with_columns((pl.col("shares") - pl.col("prev_shares")).alias("d_shares"))
        .drop("avail")
        .sort("period", "fund", "security")
    )


def breadth_change(changes: pl.DataFrame) -> pl.DataFrame:
    """Chen Hong Stein breadth: change in the share of funds holding the stock."""
    held = changes.group_by("security", "period").agg(
        (pl.col("shares") > 0).sum().alias("holders"),
        (pl.col("prev_shares") > 0).sum().alias("prev_holders"),
        pl.col("available_from").max(),
    )
    funds = changes.group_by("period").agg(pl.col("fund").n_unique().alias("n_funds"))
    return (
        held.join(funds, on="period")
        .with_columns(
            ((pl.col("holders").cast(pl.Float64) - pl.col("prev_holders").cast(pl.Float64)) / pl.col("n_funds")).alias(
                "breadth_change"
            )
        )
        .select("security", "period", "available_from", "breadth_change")
        .sort("period", "security")
    )


def conviction_net_buying(changes: pl.DataFrame, fund_assets: pl.DataFrame) -> pl.DataFrame:
    """Signed change in portfolio weight summed over funds.

    fund_assets has fund, period and assets. Weight is value over assets.
    """
    df = changes.join(fund_assets, on=["fund", "period"], how="left").join(
        fund_assets.rename({"period": "prev_period", "assets": "prev_assets"}), on=["fund", "prev_period"], how="left"
    )
    df = df.filter(pl.col("assets") > 0).with_columns(
        (pl.col("value") / pl.col("assets")).alias("w"),
        (pl.col("prev_value") / pl.col("prev_assets").fill_null(pl.col("assets"))).alias("w_prev"),
    )
    return (
        df.group_by("security", "period")
        .agg(
            (pl.col("w") - pl.col("w_prev")).sum().alias("conviction_net_buying"),
            pl.col("available_from").max(),
        )
        .sort("period", "security")
    )


def flow_induced_trading(changes: pl.DataFrame, flows: pl.DataFrame, shares_out: pl.DataFrame) -> pl.DataFrame:
    """Hypothetical trading if every fund scaled all positions by its flow (Lou 2012).

    flows has fund, period and flow_pct as a fraction of prior assets. shares_out has
    security, period and shares_out. The result is the sum of prior shares times flow
    over shares outstanding.
    """
    df = changes.join(flows, on=["fund", "period"], how="inner").join(
        shares_out, on=["security", "period"], how="inner"
    )
    return (
        df.group_by("security", "period")
        .agg(
            ((pl.col("prev_shares") * pl.col("flow_pct")).sum() / pl.col("shares_out").first()).alias("fit"),
            pl.col("available_from").max(),
        )
        .sort("period", "security")
    )


def crowding(changes: pl.DataFrame) -> pl.DataFrame:
    """Ownership concentration as the Herfindahl index of holder shares plus holder count."""
    held = changes.filter(pl.col("shares") > 0)
    tot = held.group_by("security", "period").agg(
        pl.col("shares").sum().alias("tot"),
        pl.col("fund").n_unique().alias("n_holders"),
        pl.col("available_from").max(),
    )
    df = held.join(tot, on=["security", "period"]).with_columns((pl.col("shares") / pl.col("tot")).alias("s"))
    hhi = df.group_by("security", "period").agg((pl.col("s") ** 2).sum().alias("hhi"))
    return (
        tot.join(hhi, on=["security", "period"])
        .select("security", "period", "available_from", "n_holders", "hhi")
        .sort("period", "security")
    )


def fund_turnover(changes: pl.DataFrame) -> pl.DataFrame:
    """Per fund turnover: half the summed absolute weight change in value terms."""
    df = changes.group_by("fund", "period").agg(
        (pl.col("value") - pl.col("prev_value")).abs().sum().alias("abs_change"),
        (pl.col("value").sum() + pl.col("prev_value").sum()).alias("both"),
        pl.col("available_from").max(),
    )
    return (
        df.with_columns((pl.col("abs_change") / pl.col("both")).alias("turnover"))
        .select("fund", "period", "available_from", "turnover")
        .sort("period", "fund")
    )
