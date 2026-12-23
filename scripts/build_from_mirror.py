"""Build warehouse tables from a Parquet mirror of the N-PORT data sets.

    python scripts/build_from_mirror.py --src data/raw/nport_hf --out data/warehouse

Each quarter is rewritten as the tab separated files the SEC parsers expect and then parsed
with the same code path as the official zips. Only equity positions are kept.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import polars as pl

from holdingsalpha.ingest import nport
from holdingsalpha.warehouse.schemas import validate

TABLES = ("SUBMISSION", "REGISTRANT", "FUND_REPORTED_INFO", "FUND_REPORTED_HOLDING", "IDENTIFIERS")
EQUITY = ("EC", "EP")


def _text(df: pl.DataFrame) -> pl.DataFrame:
    cols = []
    for name, dtype in df.schema.items():
        if dtype == pl.Date:
            cols.append(pl.col(name).dt.strftime("%d-%b-%Y").str.to_uppercase())
        else:
            cols.append(pl.col(name).cast(pl.String))
    return df.select(cols)


def quarter_dirs(src: Path) -> list[Path]:
    return sorted(p.parent for p in (src / "SUBMISSION").glob("year=*/quarter=*/data.parquet"))


def build_quarter(src: Path, rel: Path, out: Path) -> dict[str, int]:
    tag = f"{rel.parent.name.split('=')[1]}q{rel.name.split('=')[1]}"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for table in TABLES:
            path = src / table / rel.parent.name / rel.name / "data.parquet"
            if not path.exists():
                if table != "IDENTIFIERS":
                    raise FileNotFoundError(path)
                header = "HOLDING_ID\tIDENTIFIER_ISIN\tIDENTIFIER_TICKER\n"
                (folder / "IDENTIFIERS.tsv").write_text(header)
                continue
            lf = pl.scan_parquet(path)
            if table == "FUND_REPORTED_HOLDING":
                lf = lf.filter(pl.col("ASSET_CAT").is_in(EQUITY))
            _text(lf.collect()).write_csv(folder / f"{table}.tsv", separator="\t", quote_style="never")
        tables = {
            "filings": nport.parse_filings(folder),
            "funds": nport.parse_funds(folder),
            "positions": nport.parse_positions(folder),
        }
    counts = {}
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        validate(df, name)
        df.write_parquet(out / f"{tag}_{name}.parquet", compression="zstd")
        counts[name] = df.height
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for qdir in quarter_dirs(a.src):
        rel = qdir.relative_to(a.src / "SUBMISSION")
        tag = f"{rel.parent.name.split('=')[1]}q{rel.name.split('=')[1]}"
        if (a.out / f"{tag}_positions.parquet").exists():
            continue
        if not all((a.src / t / rel / "data.parquet").exists() for t in TABLES[:4]):
            continue
        print(rel, build_quarter(a.src, rel, a.out), flush=True)


if __name__ == "__main__":
    main()
