from __future__ import annotations

import json
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import polars as pl
import pytest

from holdingsalpha.ingest._http import Fetcher, RateLimiter, sha256_file
from holdingsalpha.ingest.sec import (
    SecClient,
    cik10,
    nport_zip_url,
    parse_dataset_links,
    sec_user_agent,
    submissions_to_frame,
    thirteenf_zip_url,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures"
UA = "holdingsalpha research test"


def test_user_agent_comes_from_environment_only() -> None:
    assert sec_user_agent({"SEC_USER_AGENT": " me contact "}) == "me contact"
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        sec_user_agent({})
    with pytest.raises(RuntimeError):
        sec_user_agent({"SEC_USER_AGENT": "  "})


def test_urls() -> None:
    assert nport_zip_url(2024, 1).endswith("/form-n-port-data-sets/2024q1_nport.zip")
    assert thirteenf_zip_url("2023q4_form13f.zip").endswith("/form-13f-data-sets/2023q4_form13f.zip")
    assert cik10(1000001) == "0001000001"
    assert cik10("0001000001") == "0001000001"
    with pytest.raises(ValueError):
        nport_zip_url(2024, 5)


def test_parse_dataset_links() -> None:
    nport = parse_dataset_links((FIX / "sec_nport_page.html").read_text(), "nport")
    assert [f.name for f in nport] == ["2023q4_nport.zip", "2024q1_nport.zip"]
    assert nport[0].url == "https://www.sec.gov/files/dera/data/form-n-port-data-sets/2023q4_nport.zip"
    f13 = parse_dataset_links((FIX / "sec_13f_page.html").read_text(), "13f")
    assert [f.name for f in f13] == ["2013q2_form13f.zip", "2023q4_form13f.zip", "01mar2024-31may2024_form13f.zip"]


def test_rate_limiter_spaces_calls_at_eight_per_second() -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    limiter = RateLimiter(8.0, clock=lambda: now[0], sleep=sleep)
    stamps = []
    for _ in range(17):
        limiter.wait()
        stamps.append(now[0])
    gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
    assert all(abs(g - 0.125) < 1e-9 for g in gaps)
    assert stamps[-1] - stamps[0] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        RateLimiter(0)


def test_fetcher_retries_sends_user_agent_and_caches(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429 if len(calls) == 1 else 503)
        return httpx.Response(200, content=b"hello")

    f = Fetcher(UA, tmp_path, transport=httpx.MockTransport(handler), backoff=0.0)
    assert f.get_bytes("https://example.test/a.txt", name="a.txt") == b"hello"
    assert len(calls) == 3
    assert calls[0].headers["user-agent"] == UA
    assert f.get_bytes("https://example.test/a.txt", name="a.txt") == b"hello"
    assert len(calls) == 3  # served from the cache


def test_fetcher_gives_up_after_retries_and_does_not_retry_404(tmp_path: Path) -> None:
    n = {"count": 0}

    def always_500(request: httpx.Request) -> httpx.Response:
        n["count"] += 1
        return httpx.Response(500)

    f = Fetcher(UA, tmp_path, transport=httpx.MockTransport(always_500), retries=2, backoff=0.0)
    with pytest.raises(httpx.HTTPStatusError):
        f.get("https://example.test/x")
    assert n["count"] == 3

    n["count"] = 0

    def not_found(request: httpx.Request) -> httpx.Response:
        n["count"] += 1
        return httpx.Response(404)

    g = Fetcher(UA, tmp_path, transport=httpx.MockTransport(not_found), backoff=0.0)
    with pytest.raises(httpx.HTTPStatusError):
        g.get("https://example.test/x")
    assert n["count"] == 1


def _zip_bytes(tmp: Path) -> bytes:
    path = tmp / "z.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("SUBMISSION.tsv", "A\tB\n1\t2\n")
    return path.read_bytes()


def test_download_dataset_is_idempotent_and_checks_zip(tmp_path: Path) -> None:
    payload = _zip_bytes(tmp_path)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path.endswith("bad_nport.zip"):
            return httpx.Response(200, content=b"<html>blocked</html>")
        return httpx.Response(200, content=payload)

    client = SecClient(tmp_path / "cache", user_agent=UA, transport=httpx.MockTransport(handler), backoff=0.0)
    path = client.download_nport(2024, 1)
    assert zipfile.is_zipfile(path)
    again = client.download_nport(2024, 1)
    assert again == path and len(seen) == 1
    assert sha256_file(path) == sha256_file(again)
    with pytest.raises(ValueError, match="zip"):
        client.fetcher.download("https://www.sec.gov/files/bad_nport.zip", name="bad.zip", expect_zip=True)
    assert not (tmp_path / "cache" / "bad.zip").exists()


def test_list_datasets_reads_the_page(tmp_path: Path) -> None:
    html = (FIX / "sec_nport_page.html").read_bytes()
    client = SecClient(
        tmp_path, user_agent=UA, transport=httpx.MockTransport(lambda r: httpx.Response(200, content=html))
    )
    assert [d.name for d in client.list_datasets("nport")] == ["2023q4_nport.zip", "2024q1_nport.zip"]


def test_submissions_frame_parses_acceptance_time_in_utc() -> None:
    payload = json.loads((FIX / "sec_submissions.json").read_text())["filings"]["recent"]
    df = submissions_to_frame(payload)
    assert df.schema["acceptance_time"] == pl.Datetime("us", "UTC")
    row = df.filter(pl.col("accession") == "0001000001-24-000010").row(0, named=True)
    assert row["acceptance_time"] == datetime(2024, 2, 28, 14, 5, 33, tzinfo=UTC)
    assert row["filing_date"] == date(2024, 2, 28)
    assert row["report_date"] == date(2023, 12, 31)


def test_filing_index_requests_padded_cik(tmp_path: Path) -> None:
    body = (FIX / "sec_submissions.json").read_bytes()
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, content=body)

    client = SecClient(tmp_path, user_agent=UA, transport=httpx.MockTransport(handler))
    df = client.filing_index(1000001)
    assert urls == ["https://data.sec.gov/submissions/CIK0001000001.json"]
    assert df.height == 2
    assert df["form"].to_list() == ["NPORT-P/A", "NPORT-P"]
