"""Monthly cross-sectional price features for every stock in the price folder.

    python scripts/make_monthly_panel.py --prices data/raw/prices_hf --out data/warehouse/monthly_panel.parquet

Features use only data up to each month end. ret_next is the following month return and is the pretraining label.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from holdingsalpha.ingest.prices import parse_ts_csv

FEATURES = ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "maxret_1m", "log_dvol"]


def load(folder: Path) -> pl.DataFrame:
    frames = []
    for path in sorted(folder.glob("*.csv")):
        try:
            frames.append(parse_ts_csv(path.read_text(), path.stem).select("ticker", "date", "close", "volume"))
        except (ValueError, pl.exceptions.PolarsError):
            continue
    return pl.concat(frames)


def monthly(daily: pl.DataFrame) -> pl.DataFrame:
    d = daily.sort("ticker", "date").with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("ticker")).log().alias("lr"),
        (pl.col("close") * pl.col("volume")).alias("dv"),
        pl.col("date").dt.month_end().alias("month_end"),
    )
    d = d.with_columns(pl.when(pl.col("lr").abs() < 1.0).then(pl.col("lr")).otherwise(None).alias("lr"))
    m = (
        d.group_by("ticker", "month_end")
        .agg(
            pl.col("close").last().alias("close"),
            pl.col("lr").std().alias("vol_1m"),
            pl.col("lr").max().alias("maxret_1m"),
            pl.col("lr").drop_nulls().len().alias("n_days"),
            pl.col("lr").sum().alias("lr_sum"),
            (pl.col("lr") ** 2).sum().alias("lr_sq"),
            pl.col("dv").mean().alias("dv"),
        )
        .sort("ticker", "month_end")
    )
    m = m.filter(pl.col("n_days") >= 10)
    g = pl.col("close")
    m = m.with_columns(
        (g / g.shift(1).over("ticker") - 1).alias("ret_1m"),
        (g / g.shift(3).over("ticker") - 1).alias("ret_3m"),
        (g / g.shift(6).over("ticker") - 1).alias("ret_6m"),
        (g.shift(1).over("ticker") / g.shift(12).over("ticker") - 1).alias("mom_12_1"),
        pl.col("dv").clip(1.0, None).log().alias("log_dvol"),
        (g.shift(-1).over("ticker") / g - 1).alias("ret_next"),
        pl.col("month_end").shift(1).over("ticker").alias("_prev"),
        pl.col("month_end").shift(-1).over("ticker").alias("_next"),
    )
    n3 = pl.col("n_days").rolling_sum(3).over("ticker")
    s3 = pl.col("lr_sum").rolling_sum(3).over("ticker")
    q3 = pl.col("lr_sq").rolling_sum(3).over("ticker")
    m = m.with_columns(((q3 - s3**2 / n3) / (n3 - 1)).clip(0.0, None).sqrt().alias("vol_3m"))
    # a return that spans a gap in the data is not a one month return
    gap = (pl.col("month_end") - pl.col("_prev")).dt.total_days() > 35
    gap_next = (pl.col("_next") - pl.col("month_end")).dt.total_days() > 35
    m = m.with_columns(
        pl.when(gap).then(None).otherwise(pl.col("ret_1m")).alias("ret_1m"),
        pl.when(gap_next | pl.col("_next").is_null()).then(None).otherwise(pl.col("ret_next")).alias("ret_next"),
    )
    keep = ["ticker", "month_end", *FEATURES, "ret_next"]
    out = m.select(keep).drop_nulls(FEATURES)
    return out.filter(pl.col("ret_next").is_null() | (pl.col("ret_next").abs() < 3.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prices", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = monthly(load(a.prices))
    out.write_parquet(a.out)
    print(out.height, out["month_end"].min(), out["month_end"].max(), out["ticker"].n_unique())


if __name__ == "__main__":
    main()
