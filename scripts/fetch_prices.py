"""Download daily prices for the tickers held by funds from an open per-ticker CSV dataset.

    python scripts/fetch_prices.py --warehouse data/warehouse --out data/raw/prices_hf

Existing files are skipped. Missing tickers are recorded in missing.txt.
"""

from __future__ import annotations

import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import polars as pl

BASE = "https://huggingface.co/datasets/AYUSHKHAIRE/all-stock-market-data-daily-updates/resolve/main"
MIN_ROWS = 25


def universe(warehouse: Path, min_rows: int = MIN_ROWS) -> pl.DataFrame:
    files = sorted(glob.glob(str(warehouse / "*_positions.parquet")))
    pos = pl.concat([pl.read_parquet(f, columns=["cusip", "ticker"]) for f in files if "q" in f.split("/")[-1]])
    return (
        pos.filter(
            pl.col("cusip").is_not_null() & (pl.col("cusip").str.len_chars() == 9) & (pl.col("cusip") != "000000000")
        )
        .group_by("cusip")
        .agg(pl.len().alias("n"), pl.col("ticker").drop_nulls().mode().first().alias("ticker"))
        .filter((pl.col("n") >= min_rows) & pl.col("ticker").is_not_null())
    )


def fetch(client: httpx.Client, ticker: str, out: Path) -> bool:
    dest = out / f"{ticker}.csv"
    if dest.exists():
        return True
    first = ticker[0].upper()
    for _ in range(3):
        try:
            r = client.get(f"{BASE}/{first}/{ticker}.csv", follow_redirects=True, timeout=60)
        except httpx.HTTPError:
            continue
        if r.status_code == 200:
            dest.write_bytes(r.content)
            return True
        if r.status_code == 404:
            return False
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warehouse", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    u = universe(a.warehouse, a.min_rows)
    u.write_parquet(a.out / "cusip_ticker.parquet")
    tickers = sorted(set(u["ticker"].to_list()))
    print(len(u), "cusips", len(tickers), "tickers", flush=True)
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(headers=headers) as client, ThreadPoolExecutor(a.workers) as pool:
        ok = list(pool.map(lambda t: fetch(client, t, a.out), tickers))
    missing = [t for t, good in zip(tickers, ok, strict=True) if not good]
    (a.out / "missing.txt").write_text("\n".join(missing))
    print("downloaded", sum(ok), "missing", len(missing))


if __name__ == "__main__":
    main()
