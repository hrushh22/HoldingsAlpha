"""Take one snapshot from every source and write it as Parquet.

Layout: <out>/<dataset>/date=YYYY-MM-DD/<HHMMSS>.parquet plus one status JSON per run.
A failing source is logged in the status file and does not stop the others.
The run fails only if every source fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from holdingsalpha.crypto.collectors.http import make_client
from holdingsalpha.crypto.collectors.sources import FETCHERS, Row


def rows_to_frame(rows: list[Row]) -> pl.DataFrame:
    """Build a frame that tolerates mixed numeric and string values by storing every venue field as text.

    Typing happens downstream where each column is cast once, so a venue changing a field type never
    breaks collection.
    """
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    data: dict[str, list[str | None]] = {k: [] for k in keys}
    for row in rows:
        for key in keys:
            value = row.get(key)
            data[key].append(
                None if value is None else (json.dumps(value) if isinstance(value, list | dict) else str(value))
            )
    frame = pl.DataFrame(data, schema={k: pl.String for k in keys})
    return frame.with_columns(pl.col("received_ms").cast(pl.Int64))


def collect(out: Path, sources: list[str] | None = None) -> dict[str, Any]:
    started = datetime.now(UTC)
    stamp = started.strftime("%H%M%S")
    day = started.strftime("%Y-%m-%d")
    status: dict[str, Any] = {"started_utc": started.isoformat(), "sources": {}}
    with make_client() as client:
        for name, fetch in FETCHERS.items():
            if sources and name not in sources:
                continue
            t0 = time.perf_counter()
            try:
                rows = fetch(client)
                frame = rows_to_frame(rows)
                path = out / name / f"date={day}" / f"{stamp}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.write_parquet(path, compression="zstd")
                status["sources"][name] = {
                    "ok": True,
                    "rows": frame.height,
                    "seconds": round(time.perf_counter() - t0, 3),
                }
            except Exception as exc:  # noqa: BLE001 - one bad venue must not stop the rest
                status["sources"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
    status_path = out / "_status" / f"date={day}" / f"{stamp}.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=2))
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/crypto/raw"))
    parser.add_argument("--source", action="append", choices=sorted(FETCHERS), help="limit to these sources")
    args = parser.parse_args(argv)
    status = collect(args.out, args.source)
    print(json.dumps(status, indent=2))
    ok = [s["ok"] for s in status["sources"].values()]
    return 0 if any(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
