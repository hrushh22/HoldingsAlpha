"""Download the M1 window (bookTicker and aggTrades, BTCUSDT and ETHUSDT) with checksum checks.

Waits while raw bookTicker zips on disk exceed a cap so the builder can convert and remove them.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import sys
import time
from pathlib import Path

import httpx

from holdingsalpha.crypto.perps.binance_files import BASE_URL, DEFAULT_DIR, download, local_path

START, END = dt.date(2023, 12, 1), dt.date(2024, 2, 29)
SYMBOLS = ("BTCUSDT", "ETHUSDT")
CAP_BYTES = 12e9


def url(kind: str, sym: str, day: dt.date) -> str:
    return f"{BASE_URL}/data/futures/um/daily/{kind}/{sym}/{sym}-{kind}-{day.isoformat()}.zip"


def raw_book_bytes() -> int:
    root = DEFAULT_DIR / "futures" / "um" / "daily" / "bookTicker"
    total = 0
    for p in root.glob("*/*.zip"):
        with contextlib.suppress(FileNotFoundError):  # removed by the builder meanwhile
            total += p.stat().st_size
    return total


def days() -> list[dt.date]:
    return [START + dt.timedelta(d) for d in range((END - START).days + 1)]


def done_marker(sym: str, day: dt.date) -> Path:
    return DEFAULT_DIR.parent / "m1" / "features" / sym / f"{day.isoformat()}.parquet"


def main() -> None:
    with httpx.Client(timeout=600) as client:
        for day in days():
            for sym in SYMBOLS:
                for kind in ("aggTrades", "bookTicker"):
                    u = url(kind, sym, day)
                    if local_path(u).exists() or (kind == "bookTicker" and done_marker(sym, day).exists()):
                        continue
                    while kind == "bookTicker" and raw_book_bytes() > CAP_BYTES:
                        time.sleep(30)
                    for attempt in range(5):
                        try:
                            download(u, client)
                            print("ok", u, flush=True)
                            break
                        except (httpx.HTTPError, ValueError) as exc:
                            print("retry", attempt, u, exc, flush=True)
                            time.sleep(10)
                    else:
                        print("failed", u, flush=True)
                        sys.exit(1)
    print("all downloads done", flush=True)


if __name__ == "__main__":
    main()
