"""Daily prices from Stooq files placed in a folder, N-PORT implied prices and a survivorship report.

Nothing here downloads or scrapes. Files are downloaded by hand from the Stooq bulk page
into a folder and `StooqFolderLoader` parses what it finds.
"""

from __future__ import annotations

import io
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import polars as pl

from holdingsalpha.warehouse.asof import sorted_inputs
from holdingsalpha.warehouse.schemas import SCHEMAS

EQUITY_CATEGORIES = ("EC", "EP")
SHARE_UNIT = "NS"


def parse_stooq(text: str, ticker: str | None = None) -> pl.DataFrame:
    """Parse one Stooq daily file into the warehouse `prices` columns.

    Two layouts are accepted. The web download has the header Date,Open,High,Low,Close,Volume
    with ISO dates. The bulk files use <TICKER>,<PER>,<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>,<OPENINT>
    with dates as YYYYMMDD. In the bulk layout the ticker column is used when `ticker` is not given
    and a trailing market suffix such as .US is removed.
    """
    raw = pl.read_csv(io.StringIO(text), infer_schema=False)
    cols = {c.strip().strip("<>").lower(): c for c in raw.columns}
    date_expr = pl.col(cols["date"]).str.strip_chars()
    parsed_date = (
        pl.when(date_expr.str.contains("-"))
        .then(date_expr.str.to_date("%Y-%m-%d", strict=False))
        .otherwise(date_expr.str.to_date("%Y%m%d", strict=False))
    )
    volume_col = cols.get("volume", cols.get("vol"))
    if ticker is not None:
        tick = pl.lit(ticker.upper())
    elif "ticker" in cols:
        tick = pl.col(cols["ticker"]).str.to_uppercase().str.replace(r"\.[A-Z]+$", "")
    else:
        raise ValueError("ticker not given and not present in the file")

    def num(name: str) -> pl.Expr:
        return pl.col(cols[name]).cast(pl.Float64, strict=False)

    out = raw.select(
        tick.alias("ticker"),
        parsed_date.alias("date"),
        num("open").alias("open"),
        num("high").alias("high"),
        num("low").alias("low"),
        num("close").alias("close"),
        (pl.col(volume_col).cast(pl.Float64, strict=False) if volume_col else pl.lit(None, dtype=pl.Float64)).alias(
            "volume"
        ),
    )
    return out.drop_nulls(["date", "close"]).select(list(SCHEMAS["prices"])).sort("date")


class PriceLoader(Protocol):
    """Anything that can return daily prices for a list of tickers."""

    def load(self, tickers: Iterable[str] | None = None) -> pl.DataFrame: ...


class StooqFolderLoader:
    """Loads every `*.txt` and `*.csv` Stooq file under a folder. Ticker comes from the file name.

    A file called `aapl.us.txt` or `AAPL.csv` gives the ticker AAPL.
    """

    def __init__(self, folder: Path | str) -> None:
        self.folder = Path(folder)

    @staticmethod
    def ticker_from_name(path: Path) -> str:
        stem = path.name
        for suffix in (".txt", ".csv"):
            if stem.lower().endswith(suffix):
                stem = stem[: -len(suffix)]
        return stem.split(".")[0].upper()

    def load(self, tickers: Iterable[str] | None = None) -> pl.DataFrame:
        wanted = {t.upper() for t in tickers} if tickers is not None else None
        frames: list[pl.DataFrame] = []
        for path in sorted([*self.folder.rglob("*.txt"), *self.folder.rglob("*.csv")]):
            tick = self.ticker_from_name(path)
            if wanted is not None and tick not in wanted:
                continue
            frames.append(parse_stooq(path.read_text(encoding="utf-8"), ticker=tick))
        if not frames:
            return pl.DataFrame(schema=SCHEMAS["prices"])
        return pl.concat(frames).sort("ticker", "date")


def implied_prices(positions: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """Quarter end implied prices: value in dollars divided by balance for long share positions.

    Only share denominated (unit NS) long equity positions with positive balance and value
    are used. Per CUSIP and report period the median across funds is the implied price and
    `total_value_usd` is the summed value of those positions. `ticker` is the most common
    ticker reported for the CUSIP in the period.
    """
    periods = filings.select("accession", "report_period")
    eq = (
        positions.join(periods, on="accession", how="inner")
        .filter(
            pl.col("asset_category").is_in(EQUITY_CATEGORIES)
            & (pl.col("units") == SHARE_UNIT)
            & (pl.col("payoff_profile") == "Long")
            & (pl.col("balance") > 0)
            & (pl.col("value_usd") > 0)
            & pl.col("cusip").is_not_null()
            & (pl.col("cusip") != "000000000")
        )
        .with_columns((pl.col("value_usd") / pl.col("balance")).alias("_px"))
    )
    return (
        eq.group_by("cusip", "report_period")
        .agg(
            pl.col("ticker").drop_nulls().mode().first().alias("ticker"),
            pl.col("_px").median().alias("implied_price"),
            pl.len().cast(pl.UInt32).alias("n_funds"),
            pl.col("value_usd").sum().alias("total_value_usd"),
        )
        .select(list(SCHEMAS["implied_prices"]))
        .sort("cusip", "report_period")
    )


def survivorship_report(
    implied: pl.DataFrame,
    closes: pl.DataFrame,
    max_gap_days: int = 5,
) -> pl.DataFrame:
    """Compare implied prices with the daily close on or before each period end.

    One row per report period with the number of securities, how many found a daily close
    within `max_gap_days`, the share of held value with a daily price (`value_coverage`) and
    the median absolute log difference between implied price and close for the matched ones.
    A low `value_coverage` means the free price source misses what funds actually held.
    """
    left = implied.with_columns(pl.col("report_period").alias("_t")).sort("_t")
    right = closes.select("ticker", pl.col("date").alias("_close_date"), pl.col("close").alias("_close")).sort(
        "_close_date"
    )
    with sorted_inputs():
        joined = left.join_asof(
            right,
            left_on="_t",
            right_on="_close_date",
            by="ticker",
            strategy="backward",
            tolerance=f"{max_gap_days}d",
        )
    joined = joined.with_columns(
        pl.col("_close").is_not_null().alias("_has"),
        (pl.col("implied_price") / pl.col("_close")).log().abs().alias("_err"),
    )
    return (
        joined.group_by("report_period")
        .agg(
            pl.len().alias("n_securities"),
            pl.col("_has").sum().alias("n_with_close"),
            (pl.col("total_value_usd").filter(pl.col("_has")).sum() / pl.col("total_value_usd").sum()).alias(
                "value_coverage"
            ),
            pl.col("_err").filter(pl.col("_has")).median().alias("median_abs_log_diff"),
        )
        .with_columns((pl.col("n_with_close") / pl.col("n_securities")).alias("count_coverage"))
        .sort("report_period")
    )


def coverage_by_year(report: pl.DataFrame) -> pl.DataFrame:
    """Value weighted coverage per calendar year from a survivorship report."""
    return (
        report.with_columns(pl.col("report_period").dt.year().alias("year"))
        .group_by("year")
        .agg(pl.col("value_coverage").mean(), pl.col("n_securities").sum())
        .sort("year")
    )


def parse_ts_csv(text: str, ticker: str) -> pl.DataFrame:
    """Parse a per ticker CSV with close, low, open, volume, high and a Unix timestamp column.

    Closes are taken as split and dividend adjusted. Rows with a missing close and
    non positive prices are dropped. The date is the UTC date of the timestamp.
    """
    df = pl.read_csv(io.StringIO(text), infer_schema_length=0)
    cols = {"close", "low", "open", "volume", "high", "timestamp"}
    if not cols.issubset(df.columns):
        raise ValueError(f"missing columns {sorted(cols - set(df.columns))}")
    out = df.select(
        pl.lit(ticker).alias("ticker"),
        pl.from_epoch(pl.col("timestamp").cast(pl.Int64, strict=False), time_unit="s").dt.date().alias("date"),
        pl.col("open").cast(pl.Float64, strict=False),
        pl.col("high").cast(pl.Float64, strict=False),
        pl.col("low").cast(pl.Float64, strict=False),
        pl.col("close").cast(pl.Float64, strict=False),
        pl.col("volume").cast(pl.Float64, strict=False),
    )
    return out.filter(pl.col("close").is_not_null() & (pl.col("close") > 0)).unique(subset=["date"]).sort("date")
