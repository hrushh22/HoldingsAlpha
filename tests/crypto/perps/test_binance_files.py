from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import httpx
import polars as pl
import pytest

from holdingsalpha.crypto.perps import binance_files as bf


def test_urls() -> None:
    assert bf.funding_rate_url("BTCUSDT", 2024, 1) == (
        "https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2024-01.zip"
    )
    assert bf.klines_url("ETHUSDT", "1h", 2023, 11) == (
        "https://data.binance.vision/data/futures/um/monthly/klines/ETHUSDT/1h/ETHUSDT-1h-2023-11.zip"
    )
    assert bf.klines_url("ETHUSDT", "1m", 2023, 11, market="spot").startswith(
        "https://data.binance.vision/data/spot/monthly/klines/ETHUSDT/1m/"
    )
    assert bf.checksum_url("https://x/a.zip") == "https://x/a.zip.CHECKSUM"
    with pytest.raises(ValueError):
        bf.klines_url("X", "1h", 2024, 1, market="margin")


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "BTCUSDT-fundingRate-2024-01.csv",
            "calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.0001\n1704096000000,8,-0.00005\n",
        )
    return buf.getvalue()


def test_checksum_parsing_and_verification() -> None:
    data = _zip_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert bf.verify(data, f"{digest}  BTCUSDT-fundingRate-2024-01.zip\n")
    assert not bf.verify(data + b"x", f"{digest}  file.zip")
    with pytest.raises(ValueError):
        bf.parse_checksum("not a digest  file.zip")


def _client(zip_data: bytes, digest: str) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".CHECKSUM"):
            return httpx.Response(200, text=f"{digest}  f.zip\n")
        return httpx.Response(200, content=zip_data)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_writes_verified_file_and_reads_it(tmp_path: Path) -> None:
    data = _zip_bytes()
    url = bf.funding_rate_url("BTCUSDT", 2024, 1)
    path = bf.download(url, _client(data, hashlib.sha256(data).hexdigest()), tmp_path)
    assert path.read_bytes() == data
    assert path == tmp_path / "futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2024-01.zip"
    df = bf.read_funding_zip(path)
    assert df.columns == ["ts_ms", "funding_rate"]
    assert df["ts_ms"].to_list() == [1704067200000, 1704096000000]


def test_download_rejects_bad_checksum_and_leaves_nothing(tmp_path: Path) -> None:
    url = bf.funding_rate_url("BTCUSDT", 2024, 1)
    with pytest.raises(ValueError):
        bf.download(url, _client(_zip_bytes(), "0" * 64), tmp_path)
    assert not list(tmp_path.rglob("*.zip*"))


def test_read_klines_with_and_without_header(tmp_path: Path) -> None:
    row = "1704067200000,1,2,0.5,1.5,10,1704070799999,15,3,5,7,0"
    head = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"  # noqa: E501
    for name, text in (("a", row + "\n"), ("b", head + "\n" + row + "\n")):
        p = tmp_path / f"{name}.zip"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("k.csv", text)
        df = bf.read_klines_zip(p)
        assert df.height == 1 and df["close"][0] == 1.5 and isinstance(df, pl.DataFrame)
