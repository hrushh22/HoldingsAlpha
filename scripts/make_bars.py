"""Write OHLCV eight hour bars for the desk symbols to data/warehouse/bars_8h.parquet.

python scripts/make_bars.py --root data/crypto/binance
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from holdingsalpha.crypto.perps import binance_files as bf
from holdingsalpha.desk.data import SYMBOLS

ROOT = Path(__file__).resolve().parents[1]


def load(root: Path, symbol: str) -> pl.DataFrame:
    folder = root / "futures/um/monthly/klines" / symbol / "8h"
    frames = [bf.read_klines_zip(p) for p in sorted(folder.glob("*.zip"))]
    df = pl.concat(frames, how="vertical_relaxed")
    ts = pl.col("open_time").cast(pl.Int64)
    return (
        df.select(
            pl.when(ts > 10**14).then(ts // 1000).otherwise(ts).alias("ts"),
            pl.lit(symbol).alias("symbol"),
            *[pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close", "volume")],
            pl.col("quote_volume").cast(pl.Float64).alias("amount"),
        )
        .unique("ts")
        .sort("ts")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "crypto" / "binance")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "warehouse" / "bars_8h.parquet")
    a = ap.parse_args()
    bars = pl.concat([load(a.root, s) for s in SYMBOLS])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    bars.write_parquet(a.out)
    print(bars.group_by("symbol").agg(pl.len(), pl.col("ts").min().alias("first"), pl.col("ts").max().alias("last")))


if __name__ == "__main__":
    main()
