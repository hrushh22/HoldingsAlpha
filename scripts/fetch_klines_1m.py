"""Download monthly one minute kline zips of USD-M perpetuals from data.binance.vision with checksum checks.

python scripts/fetch_klines_1m.py --root data/crypto/binance --start 2020-01 --end 2026-11
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from holdingsalpha.crypto.perps import binance_files as bf

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"]


def months(start: str, end: str) -> list[tuple[int, int]]:
    y, m = (int(x) for x in start.split("-"))
    ye, me = (int(x) for x in end.split("-"))
    out = []
    while (y, m) <= (ye, me):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def urls(symbols: list[str], start: str, end: str) -> list[str]:
    return [bf.klines_url(s, "1m", y, m, "futures") for s in symbols for y, m in months(start, end)]


def fetch(client: httpx.Client, url: str, root: Path, retries: int = 3) -> str:
    if bf.local_path(url, root).exists():
        return "have"
    for attempt in range(retries):
        try:
            bf.download(url, client, root)
            return "ok"
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return "missing"
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(2.0 * (attempt + 1))
    return "error"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=bf.DEFAULT_DIR)
    ap.add_argument("--start", default="2020-01")
    ap.add_argument("--end", default="2026-11")
    ap.add_argument("--symbols", nargs="*", default=SYMBOLS)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    todo = urls(a.symbols, a.start, a.end)
    counts: Counter[str] = Counter()
    with httpx.Client(timeout=120) as client, ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(fetch, client, u, a.root): u for u in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            status = fut.result()
            counts[status] += 1
            if status in ("error", "missing"):
                print(f"{status} {futs[fut]}", flush=True)
            if i % 50 == 0:
                print(f"{i}/{len(todo)} {dict(counts)}", flush=True)
    print(f"done {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
