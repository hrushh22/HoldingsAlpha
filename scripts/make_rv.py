"""Build data/warehouse/rv_hourly.parquet from the one minute kline zips.

python scripts/make_rv.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from holdingsalpha.crypto.perps import binance_files as bf
from holdingsalpha.vol import data

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"]
OUT = Path(__file__).resolve().parents[1] / "data" / "warehouse" / "rv_hourly.parquet"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=bf.DEFAULT_DIR)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--symbols", nargs="*", default=SYMBOLS)
    a = ap.parse_args()
    parts = []
    for s in a.symbols:
        h = data.hourly_rv(data.minute_frame(data.symbol_zips(a.root, s)), s)
        first, last = h["ts"].min(), h["ts"].max()
        print(f"{s} hours={h.height} first={first!s} last={last!s}", flush=True)
        parts.append(h)
    out = pl.concat(parts).sort(["symbol", "ts"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(a.out)
    print(f"wrote {a.out} rows={out.height}")


if __name__ == "__main__":
    main()
