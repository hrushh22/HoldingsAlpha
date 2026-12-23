"""Download monthly funding and 8 hour kline files from data.binance.vision with checksum checks.

python scripts/fetch_binance.py --root data/crypto/binance --start 2020-01 --end 2026-11
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
    out = []
    for s in symbols:
        for y, m in months(start, end):
            out.append(bf.funding_rate_url(s, y, m))
            out.append(bf.klines_url(s, "8h", y, m, "futures"))
            out.append(bf.klines_url(s, "8h", y, m, "spot"))
    return out


def fetch(client: httpx.Client, url: str, root: Path) -> str:
    if bf.local_path(url, root).exists():
        return "have"
    try:
        bf.download(url, client, root)
        return "ok"
    except httpx.HTTPStatusError as exc:
        return "missing" if exc.response.status_code == 404 else "error"
    except (httpx.HTTPError, ValueError):
        return "error"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--start", default="2020-01")
    ap.add_argument("--end", default="2026-11")
    ap.add_argument("--symbols", nargs="*", default=SYMBOLS)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    todo = urls(a.symbols, a.start, a.end)
    with httpx.Client(timeout=60) as client, ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(lambda u: fetch(client, u, a.root), todo))
    for k in ("ok", "have", "missing", "error"):
        print(k, results.count(k))


if __name__ == "__main__":
    main()
