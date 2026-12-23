"""Join holdings features with prices into one stock by quarter frame for modelling.

python scripts/make_study_frame.py --warehouse data/warehouse --prices data/raw/prices_hf
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import polars as pl

from holdingsalpha.features.dataset import build_features, load_table
from holdingsalpha.features.returns import add_returns, quarter_end_prices, quarter_index
from holdingsalpha.ingest.prices import parse_ts_csv


def load_prices(folder: Path) -> pl.DataFrame:
    frames = []
    for path in sorted(folder.glob("*.csv")):
        try:
            frames.append(parse_ts_csv(path.read_text(), path.stem).select("ticker", "date", "close"))
        except (ValueError, pl.exceptions.PolarsError):
            continue
    return pl.concat(frames)


def quarterly_vol(prices: pl.DataFrame, ends: list[date]) -> pl.DataFrame:
    """Standard deviation of daily log returns over the quarter ending at each date."""
    daily = prices.sort("ticker", "date").with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("ticker")).log().alias("lr")
    )
    daily = daily.drop_nulls("lr").filter(pl.col("lr").abs() < 1.0)
    edges = pl.DataFrame({"period": ends}).sort("period").with_columns(pl.col("period").shift(1).alias("start"))
    out = daily.sort("date").join_asof(edges.sort("period"), left_on="date", right_on="period", strategy="forward")
    out = out.drop_nulls(["period", "start"]).filter(pl.col("date") > pl.col("start"))
    return (
        out.group_by("ticker", "period")
        .agg(pl.col("lr").std().alias("vol"), pl.len().alias("n"))
        .filter(pl.col("n") >= 40)
        .drop("n")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warehouse", type=Path, required=True)
    ap.add_argument("--prices", type=Path, required=True)
    a = ap.parse_args()
    cache = a.warehouse / "features.parquet"
    feats = (
        pl.read_parquet(cache)
        if cache.exists()
        else build_features(load_table(a.warehouse, "filings"), load_table(a.warehouse, "positions"))
    )
    if not cache.exists():
        feats.write_parquet(cache)
    cmap = pl.read_parquet(a.prices / "cusip_ticker.parquet").select("cusip", "ticker")
    feats = feats.join(cmap, on="cusip", how="inner").with_columns(quarter_index("period").alias("qi"))
    prices = load_prices(a.prices)
    ends = [pl.Series([date(y, m, 1)]).dt.month_end()[0] for y in range(2018, 2028) for m in (3, 6, 9, 12)]
    rets = add_returns(quarter_end_prices(prices, ends))
    vol = quarterly_vol(prices, ends)
    df = (
        feats.join(rets, on=["ticker", "qi"], how="inner")
        .join(vol, on=["ticker", "period"], how="left")
        .drop_nulls(["target", "rev", "mom", "vol"])
        .filter(pl.col("target").abs() < 3.0)
        .with_columns(pl.col("held_value").log().alias("log_held"))
        .filter(pl.col("log_held").is_finite())
        .unique(subset=["ticker", "period"], keep="first")
        .sort("period", "ticker")
    )
    out = a.warehouse / "study_frame.parquet"
    df.write_parquet(out)
    print(out, df.height, df["period"].min(), df["period"].max())


if __name__ == "__main__":
    main()
