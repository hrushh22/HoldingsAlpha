"""Turn downloaded M1 zips into per day feature parquet and sequence arrays, then drop raw book zips.

The sha256 of every removed zip is kept in data/crypto/m1/removed_zips.csv so the files can be refetched and checked.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import sys
import time

import numpy as np

from holdingsalpha.crypto.micro import orderflow as of
from holdingsalpha.crypto.perps.binance_files import DEFAULT_DIR, local_path

sys.path.insert(0, str(DEFAULT_DIR.parents[2] / "scripts"))
from m1_download import SYMBOLS, days, url  # noqa: E402

OUT = DEFAULT_DIR.parent / "m1"
ANCHOR_MS = 5_000


def build(sym: str, day: dt.date, keep_raw: bool) -> None:
    feat_path = OUT / "features" / sym / f"{day.isoformat()}.parquet"
    if feat_path.exists():
        return
    bz, tz = local_path(url("bookTicker", sym, day)), local_path(url("aggTrades", sym, day))
    while not (bz.exists() and tz.exists()):
        time.sleep(20)
    t0 = time.time()
    book, trades = of.read_book_zip(bz), of.read_trades_zip(tz)
    start = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp() * 1000)
    frame = of.clock_frame(book, trades, start)
    anchors = frame["ts"].to_numpy()
    anchors = anchors[(anchors - start) % ANCHOR_MS == 0]
    seq, valid = of.sequences(book, of.event_features(book, trades), anchors)
    seq_dir = OUT / "seq" / sym
    seq_dir.mkdir(parents=True, exist_ok=True)
    np.savez(seq_dir / f"{day.isoformat()}.npz", x=seq, ts=anchors[valid])
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(feat_path.with_suffix(".part"))
    feat_path.with_suffix(".part").replace(feat_path)
    if not keep_raw:
        digest = hashlib.sha256(bz.read_bytes()).hexdigest()
        with (OUT / "removed_zips.csv").open("a") as fh:
            fh.write(f"{url('bookTicker', sym, day)},{digest},{bz.stat().st_size}\n")
        bz.unlink()
    print(sym, day, len(book), frame.height, int(valid.sum()), f"{time.time() - t0:.0f}s", flush=True)


def main() -> None:
    keep_raw = "--keep-raw" in sys.argv
    for day in days():
        for sym in SYMBOLS:
            build(sym, day, keep_raw)
    print("build done", flush=True)


if __name__ == "__main__":
    main()
