from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import httpx
import polars as pl
import pytest

from holdingsalpha.ingest._http import Fetcher
from holdingsalpha.ingest.fred import load_series, parse_fred_csv, series_url
from holdingsalpha.ingest.french import FILES, load_factors, parse_french_csv, read_french_zip
from holdingsalpha.warehouse.schemas import SCHEMAS, validate

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def test_french_daily_percent_to_decimal_and_missing() -> None:
    df = parse_french_csv((FIX / "french_ff5_daily.csv").read_text())
    assert df.columns == ["date", "mkt_rf", "smb", "hml", "rmw", "cma", "rf"]
    assert df["date"].to_list() == [date(1963, 7, 1), date(1963, 7, 2), date(1963, 7, 3)]
    assert df["mkt_rf"].to_list() == pytest.approx([-0.0067, 0.0079, 0.0063])
    assert df["rf"].to_list()[:2] == pytest.approx([0.00012, 0.00012])
    assert df["rf"][2] is None  # -99.99 sentinel


def test_french_monthly_uses_month_end_and_skips_annual_block() -> None:
    df = parse_french_csv((FIX / "french_ff5_monthly.csv").read_text())
    assert df["date"].to_list() == [date(1963, 7, 31), date(1963, 8, 31), date(1964, 2, 29)]
    assert df["cma"][0] == pytest.approx(-0.0116)


def test_french_momentum_header_is_trimmed() -> None:
    df = parse_french_csv((FIX / "french_mom_daily.csv").read_text())
    assert df.columns == ["date", "mom"]
    assert df["mom"].to_list()[:2] == pytest.approx([0.0031, -0.0020])
    assert df["mom"][2] is None


def test_french_rejects_text_without_data() -> None:
    with pytest.raises(ValueError):
        parse_french_csv("hello\nworld\n")


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def test_load_factors_joins_ff5_and_momentum(tmp_path: Path) -> None:
    files = {
        FILES["ff5_daily"]: _zip(
            "F-F_Research_Data_5_Factors_2x3_daily.CSV", (FIX / "french_ff5_daily.csv").read_text()
        ),
        FILES["mom_daily"]: _zip("F-F_Momentum_Factor_daily.CSV", (FIX / "french_mom_daily.csv").read_text()),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=files[request.url.path.rsplit("/", 1)[-1]])

    fetcher = Fetcher("holdingsalpha research", tmp_path, transport=httpx.MockTransport(handler))
    df = load_factors(fetcher, "daily")
    validate(df, "factors")
    assert df.columns == list(SCHEMAS["factors"])
    assert df["mom"][0] == pytest.approx(0.0031)
    zpath = tmp_path / FILES["mom_daily"]
    assert read_french_zip(zpath).height == 3


def test_fred_parse_missing_and_percent() -> None:
    df = parse_fred_csv((FIX / "fred_DGS10.csv").read_text(), "DGS10")
    assert df.schema == pl.Schema({"date": pl.Date, "series_id": pl.String, "value": pl.Float64})
    assert df["value"].to_list() == [None, 3.95, 3.91, None]
    dec = parse_fred_csv((FIX / "fred_DGS10.csv").read_text(), "DGS10", percent=True)
    assert dec["value"][1] == pytest.approx(0.0395)
    assert df["date"][0] == date(2024, 1, 1)
    validate(df, "macro")


def test_fred_legacy_header() -> None:
    df = parse_fred_csv((FIX / "fred_legacy_VIXCLS.csv").read_text(), "VIXCLS")
    assert df["value"].to_list() == [13.2, None, 14.04]


def test_load_series_url_and_percent_default(tmp_path: Path) -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, content=(FIX / "fred_DGS10.csv").read_bytes())

    fetcher = Fetcher("holdingsalpha research", tmp_path, transport=httpx.MockTransport(handler))
    df = load_series(fetcher, "DGS10")
    assert urls == [series_url("DGS10")] == ["https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"]
    assert df["value"][1] == pytest.approx(0.0395)
    assert load_series(fetcher, "DGS10", percent=False)["value"][1] == 3.95
