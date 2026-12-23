"""Download the SEC N-PORT and 13F data sets and write one Parquet file per data set and table.

    SEC_USER_AGENT="project name contact" python scripts/build_warehouse.py --out data/raw --kind 13f --limit 1

A data set is skipped when its output already exists so an interrupted run resumes.
Each zip is deleted after parsing to keep disk use small.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

from holdingsalpha.ingest import nport, thirteenf
from holdingsalpha.ingest.sec import DatasetFile, SecClient
from holdingsalpha.warehouse.schemas import validate

EQUITY = ("EC", "EP")


def build_one(client: SecClient, item: DatasetFile, out: Path) -> dict[str, int]:
    marker = out / item.kind / f"{item.name}.done.json"
    if marker.exists():
        return json.loads(marker.read_text())
    zpath = client.download_dataset(item)
    folder = out / item.kind
    folder.mkdir(parents=True, exist_ok=True)
    stem = item.name.removesuffix(".zip")
    counts: dict[str, int] = {}
    if item.kind == "nport":
        tables = {
            "filings": nport.parse_filings(zpath),
            "funds": nport.parse_funds(zpath),
            "positions": nport.parse_positions(zpath).filter(pl.col("asset_category").is_in(EQUITY)),
        }
    else:
        tables = {
            "thirteenf_filings": thirteenf.parse_filings(zpath),
            "thirteenf_holdings": thirteenf.parse_holdings(zpath),
        }
    for name, df in tables.items():
        validate(df, name)
        df.write_parquet(folder / f"{stem}_{name}.parquet", compression="zstd")
        counts[name] = df.height
    marker.write_text(json.dumps(counts))
    zpath.unlink(missing_ok=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--kind", choices=["nport", "13f", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="newest N data sets per kind, 0 for all")
    ap.add_argument("--rate", type=float, default=5.0)
    a = ap.parse_args()
    client = SecClient(a.cache or a.out / "_cache", rate=a.rate)
    kinds = ["nport", "13f"] if a.kind == "both" else [a.kind]
    for kind in kinds:
        items = client.list_datasets(kind)  # type: ignore[arg-type]
        if a.limit:
            items = items[-a.limit :]
        for item in items:
            try:
                counts = build_one(client, item, a.out)
                print(kind, item.name, counts, flush=True)
            except Exception as exc:
                print("FAILED", kind, item.name, repr(exc)[:300], file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
