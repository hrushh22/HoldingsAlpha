"""Read the tab separated tables of an SEC data set from a zip file or an extracted folder."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from pathlib import Path

import polars as pl


def read_table(source: Path, table: str, columns: Sequence[str] | None = None) -> pl.DataFrame:
    """Read `<table>.tsv` as all string columns. Empty cells become null.

    `source` is either a data set zip or a folder holding the extracted files. Only the
    requested columns are kept when given (all must exist).
    """
    source = Path(source)
    target = f"{table}.tsv".lower()
    if source.is_dir():
        matches = [p for p in source.iterdir() if p.name.lower() == target]
        if not matches:
            raise FileNotFoundError(f"{table}.tsv not found in {source}")
        data: bytes | Path = matches[0]
    else:
        with zipfile.ZipFile(source) as zf:
            members = [n for n in zf.namelist() if n.rsplit("/", 1)[-1].lower() == target]
            if not members:
                raise FileNotFoundError(f"{table}.tsv not found in {source}")
            data = zf.read(members[0])
    kwargs = {
        "separator": "\t",
        "infer_schema": False,
        "quote_char": None,
        "null_values": [""],
        "truncate_ragged_lines": True,
        "columns": list(columns) if columns is not None else None,
    }
    if isinstance(data, Path):
        return pl.read_csv(data, **kwargs)  # type: ignore[arg-type]
    return pl.read_csv(io.BytesIO(data), **kwargs)  # type: ignore[arg-type]


def parse_sec_date(col: str) -> pl.Expr:
    """Parse the DD-MON-YYYY dates used by the SEC data sets (case insensitive)."""
    return pl.col(col).str.to_titlecase().str.to_date("%d-%b-%Y", strict=False)


def to_float(col: str) -> pl.Expr:
    """Cast a string column to Float64 with bad values as null."""
    return pl.col(col).cast(pl.Float64, strict=False)
