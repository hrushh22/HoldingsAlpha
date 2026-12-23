"""FRED series through the official CSV download URL, which needs no key."""

from __future__ import annotations

import io

import polars as pl

from holdingsalpha.ingest._http import Fetcher

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

# Series quoted in percent that load_series converts to decimals by default.
PERCENT_SERIES = frozenset({"DGS10", "DGS2", "DGS3MO", "DFF", "T10Y2Y", "BAA10Y", "TEDRATE", "BAMLH0A0HYM2"})
DEFAULT_SERIES = ("DGS10", "DGS3MO", "T10Y2Y", "BAA10Y", "VIXCLS", "BAMLH0A0HYM2", "CPIAUCSL")


def series_url(series: str) -> str:
    """Download URL for a FRED series id."""
    return FRED_URL.format(series=series)


def parse_fred_csv(text: str, series: str, percent: bool = False) -> pl.DataFrame:
    """Parse a FRED CSV into `date`, `series_id` and `value`.

    The first column is `observation_date` (older files use `DATE`). A dot marks a
    missing value. With `percent` the values are divided by 100.
    """
    raw = pl.read_csv(io.StringIO(text), infer_schema=False)
    date_col, value_col = raw.columns[0], raw.columns[1]
    value = pl.col(value_col).str.strip_chars().cast(pl.Float64, strict=False)
    if percent:
        value = value / 100.0
    return raw.select(
        pl.col(date_col).str.to_date("%Y-%m-%d").alias("date"),
        pl.lit(series).alias("series_id"),
        value.alias("value"),
    )


def load_series(fetcher: Fetcher, series: str, percent: bool | None = None, use_cache: bool = False) -> pl.DataFrame:
    """Download and parse one series. `percent` defaults to True for known percent series.

    FRED revises some series so the cache is off by default.
    """
    text = fetcher.get_bytes(series_url(series), name=f"fred_{series}.csv", use_cache=use_cache).decode("utf-8")
    return parse_fred_csv(text, series, percent=series in PERCENT_SERIES if percent is None else percent)
