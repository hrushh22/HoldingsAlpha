"""SEC client: quarterly Form N-PORT and Form 13F data set zips and the EDGAR submissions API.

The SEC asks every automated client to send a User-Agent that names a contact. The string
is read from the environment variable SEC_USER_AGENT and nothing is hardcoded. Requests are
limited to 8 per second (the SEC limit is 10).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import httpx
import polars as pl

from holdingsalpha.ingest._http import Fetcher, RateLimiter

USER_AGENT_ENV = "SEC_USER_AGENT"
SEC_HOST = "https://www.sec.gov"
NPORT_PAGE = f"{SEC_HOST}/data-research/sec-markets-data/form-n-port-data-sets"
THIRTEENF_PAGE = f"{SEC_HOST}/data-research/sec-markets-data/form-13f-data-sets"
NPORT_ZIP_BASE = f"{SEC_HOST}/files/dera/data/form-n-port-data-sets"
THIRTEENF_ZIP_BASE = f"{SEC_HOST}/files/structureddata/data/form-13f-data-sets"
SUBMISSIONS_BASE = "https://data.sec.gov/submissions"

Kind = Literal["nport", "13f"]
_ZIP_LINK = re.compile(r'href="([^"]+\.zip)"', re.IGNORECASE)


@dataclass(frozen=True)
class DatasetFile:
    """One downloadable quarterly data set zip."""

    kind: Kind
    name: str
    url: str


def sec_user_agent(env: Mapping[str, str] | None = None) -> str:
    """The User-Agent string from SEC_USER_AGENT. Raises when it is missing or blank."""
    source = os.environ if env is None else env
    value = source.get(USER_AGENT_ENV, "").strip()
    if not value:
        raise RuntimeError(
            f"Set {USER_AGENT_ENV} to a contact string such as 'Your Name your@address' before calling the SEC."
        )
    return value


def nport_zip_url(year: int, quarter: int) -> str:
    """URL of the N-PORT data set for a calendar quarter."""
    if quarter not in (1, 2, 3, 4):
        raise ValueError("quarter must be 1 to 4")
    return f"{NPORT_ZIP_BASE}/{year}q{quarter}_nport.zip"


def thirteenf_zip_url(name: str) -> str:
    """URL of a 13F data set by file name. Names are quarterly before 2024 and date ranges after."""
    return f"{THIRTEENF_ZIP_BASE}/{name}"


def parse_dataset_links(html: str, kind: Kind, base: str = SEC_HOST) -> list[DatasetFile]:
    """Extract the zip links of a data sets page, oldest first, without duplicates."""
    marker = "nport" if kind == "nport" else "form13f"
    seen: dict[str, DatasetFile] = {}
    for href in _ZIP_LINK.findall(html):
        name = href.rsplit("/", 1)[-1]
        if marker not in name.lower():
            continue
        url = href if href.startswith("http") else f"{base}{href}" if href.startswith("/") else f"{base}/{href}"
        seen.setdefault(name, DatasetFile(kind, name, url))
    return sorted(seen.values(), key=lambda f: _sort_key(f.name))


_MONTHS = {
    m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)
}


def _sort_key(name: str) -> tuple[int, int, int]:
    """Chronological key for names like 2023q4_form13f.zip and 01mar2024-31may2024_form13f.zip."""
    m = re.match(r"(\d{4})q(\d)", name)
    if m:
        return int(m[1]), int(m[2]) * 3, 1
    m = re.match(r"(\d{2})([a-z]{3})(\d{4})", name.lower())
    if m:
        return int(m[3]), _MONTHS.get(m[2], 0), int(m[1])
    return 0, 0, 0


def cik10(cik: int | str) -> str:
    """Zero padded 10 digit CIK."""
    return str(int(cik)).zfill(10)


def _parse_acceptance(col: str) -> pl.Expr:
    return (
        pl.col(col)
        .str.strip_suffix("Z")
        .str.to_datetime("%Y-%m-%dT%H:%M:%S%.f", strict=False)
        .dt.replace_time_zone("UTC")
        .dt.cast_time_unit("us")
    )


def submissions_to_frame(payload: Mapping[str, Any]) -> pl.DataFrame:
    """Turn a columnar block of the submissions API (`filings.recent` layout) into a frame."""
    cols = {k: list(v) for k, v in payload.items() if isinstance(v, list)}
    n = len(cols.get("accessionNumber", []))
    for name in ("accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form", "primaryDocument"):
        cols.setdefault(name, [""] * n)
    df = pl.DataFrame(
        {
            k: cols[k]
            for k in ("accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form", "primaryDocument")
        }
    )
    return df.select(
        pl.col("accessionNumber").alias("accession"),
        pl.col("form"),
        pl.col("filingDate").str.to_date("%Y-%m-%d", strict=False).alias("filing_date"),
        pl.col("reportDate").str.to_date("%Y-%m-%d", strict=False).alias("report_date"),
        _parse_acceptance("acceptanceDateTime").alias("acceptance_time"),
        pl.col("primaryDocument").alias("primary_document"),
    )


class SecClient:
    """Rate limited and cached access to sec.gov and data.sec.gov."""

    def __init__(
        self,
        cache_dir: Path | str,
        user_agent: str | None = None,
        rate: float = 8.0,
        transport: httpx.BaseTransport | None = None,
        limiter: RateLimiter | None = None,
        retries: int = 4,
        backoff: float = 1.0,
    ) -> None:
        self.fetcher = Fetcher(
            user_agent or sec_user_agent(),
            Path(cache_dir),
            limiter=limiter or RateLimiter(rate),
            retries=retries,
            backoff=backoff,
            transport=transport,
        )

    def list_datasets(self, kind: Kind) -> list[DatasetFile]:
        """Read the data sets page and list the zips it links to. The page is never cached."""
        page = NPORT_PAGE if kind == "nport" else THIRTEENF_PAGE
        html = self.fetcher.get_bytes(page, use_cache=False).decode("utf-8", errors="replace")
        return parse_dataset_links(html, kind)

    def download_dataset(self, item: DatasetFile) -> Path:
        """Download one zip into the cache. An existing file is reused."""
        return self.fetcher.download(item.url, name=f"{item.kind}_{item.name}", expect_zip=True)

    def download_nport(self, year: int, quarter: int) -> Path:
        """Download the N-PORT data set of a quarter by its known URL."""
        url = nport_zip_url(year, quarter)
        return self.fetcher.download(url, name=f"nport_{year}q{quarter}_nport.zip", expect_zip=True)

    def submissions(self, cik: int | str) -> dict[str, Any]:
        """Raw JSON of the submissions API for a CIK, cached on disk per day."""
        url = f"{SUBMISSIONS_BASE}/CIK{cik10(cik)}.json"
        name = f"submissions_CIK{cik10(cik)}_{date.today().isoformat()}.json"
        data = json.loads(self.fetcher.get_bytes(url, name=name))
        assert isinstance(data, dict)
        return data

    def filing_index(self, cik: int | str, include_older: bool = False) -> pl.DataFrame:
        """Filing list of a company with acceptance times in UTC.

        Columns are accession, form, filing_date, report_date, acceptance_time and
        primary_document. Older filings live in extra files named in `filings.files`.
        """
        data = self.submissions(cik)
        filings = data.get("filings", {})
        frames = [submissions_to_frame(filings.get("recent", {}))]
        if include_older:
            for extra in filings.get("files", []):
                fname = extra["name"]
                raw = self.fetcher.get_bytes(f"{SUBMISSIONS_BASE}/{fname}", name=f"submissions_{fname}")
                frames.append(submissions_to_frame(json.loads(raw)))
        return pl.concat(frames, how="vertical").unique(subset="accession", keep="first", maintain_order=True)
