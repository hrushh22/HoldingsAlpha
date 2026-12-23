"""Kenneth French data library: download and parse the FF5 and momentum factor files.

Files are zips holding one CSV with a text preamble, a header line that starts with a
comma, the data rows and (in monthly files) an annual block after a blank line. Values
are in percent and are converted to decimals. The sentinels -99.99 and -999 mean missing.
"""

from __future__ import annotations

import io
import re
import zipfile
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from holdingsalpha.ingest._http import Fetcher

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
FILES = {
    "ff5_daily": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "ff5_monthly": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom_daily": "F-F_Momentum_Factor_daily_CSV.zip",
    "mom_monthly": "F-F_Momentum_Factor_CSV.zip",
}
MISSING = (-99.99, -999.0)

_DATA_ROW = re.compile(r"^\s*(\d{6}|\d{8})\s*,")


def _column_name(raw: str) -> str:
    return raw.strip().lower().replace("-", "_")


def _month_end(year: int, month: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return nxt - timedelta(days=1)


def parse_french_csv(text: str) -> pl.DataFrame:
    """Parse the text of one French CSV file into `date` plus decimal return columns.

    Six digit dates are monthly and map to the month end. Reading stops at the first
    non data line after the data started, which skips the annual block and copyright note.
    """
    header: list[str] | None = None
    rows: list[list[str]] = []
    last_comma_line: str | None = None
    for line in text.splitlines():
        if _DATA_ROW.match(line):
            if header is None:
                if last_comma_line is None:
                    raise ValueError("data rows found before a header line")
                header = [_column_name(c) for c in last_comma_line.split(",")[1:]]
            rows.append([c.strip() for c in line.split(",")])
        elif rows:
            if line.strip():
                break
        elif line.lstrip().startswith(","):
            last_comma_line = line
    if header is None:
        raise ValueError("no data rows found")
    dates: list[date] = []
    for r in rows:
        s = r[0]
        dates.append(date(int(s[:4]), int(s[4:6]), int(s[6:8])) if len(s) == 8 else _month_end(int(s[:4]), int(s[4:6])))
    data: dict[str, list[float | None]] = {}
    for i, name in enumerate(header, start=1):
        vals: list[float | None] = []
        for r in rows:
            v = float(r[i]) if i < len(r) and r[i] != "" else None
            vals.append(None if v is None or v in MISSING else v / 100.0)
        data[name] = vals
    return pl.DataFrame({"date": dates, **data}, schema_overrides={"date": pl.Date})


def read_french_zip(path: Path) -> pl.DataFrame:
    """Parse the first CSV inside a French zip file."""
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        text = io.TextIOWrapper(io.BytesIO(zf.read(name)), encoding="latin-1").read()
    return parse_french_csv(text)


def download_french(fetcher: Fetcher, key: str) -> Path:
    """Download one of the files in `FILES` into the fetcher cache."""
    name = FILES[key]
    return fetcher.download(f"{BASE}/{name}", name=name, expect_zip=True)


def load_factors(fetcher: Fetcher, frequency: str = "daily") -> pl.DataFrame:
    """FF5 plus momentum on one date axis with the warehouse `factors` columns."""
    ff5 = read_french_zip(download_french(fetcher, f"ff5_{frequency}"))
    mom = read_french_zip(download_french(fetcher, f"mom_{frequency}"))
    return ff5.join(mom.rename({c: "mom" for c in mom.columns if c != "date"}), on="date", how="left").sort("date")
