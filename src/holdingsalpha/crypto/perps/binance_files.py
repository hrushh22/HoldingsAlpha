"""Downloader for Binance public bulk data (data.binance.vision) with sha256 verification."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import httpx
import polars as pl

BASE_URL = "https://data.binance.vision"
DEFAULT_DIR = Path(__file__).resolve().parents[4] / "data" / "crypto" / "binance"


def funding_rate_url(symbol: str, year: int, month: int) -> str:
    """URL of the monthly USD-M futures funding rate zip."""
    return f"{BASE_URL}/data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{year:04d}-{month:02d}.zip"


def klines_url(symbol: str, interval: str, year: int, month: int, market: str = "futures") -> str:
    """URL of a monthly klines zip. market is futures (USD-M) or spot."""
    if market == "futures":
        root = "data/futures/um"
    elif market == "spot":
        root = "data/spot"
    else:
        raise ValueError(f"unknown market {market}")
    return f"{BASE_URL}/{root}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{year:04d}-{month:02d}.zip"


def checksum_url(url: str) -> str:
    """The checksum file sits next to the zip."""
    return url + ".CHECKSUM"


def parse_checksum(text: str) -> str:
    """Hex digest from a line formatted as 'digest  filename'."""
    token = text.strip().split()[0].lower()
    if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("not a sha256 checksum")
    return token


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify(data: bytes, checksum_text: str) -> bool:
    """True when the sha256 of data matches the published checksum."""
    return sha256_of(data) == parse_checksum(checksum_text)


def local_path(url: str, root: Path = DEFAULT_DIR) -> Path:
    """Where a downloaded file is stored, mirroring the path of the url."""
    return root / url.removeprefix(BASE_URL + "/data/")


def download(url: str, client: httpx.Client, root: Path = DEFAULT_DIR) -> Path:
    """Download one zip, verify it against its checksum file and write it atomically.

    Raises ValueError on a mismatch and leaves nothing on disk in that case.
    """
    zip_bytes = client.get(url, follow_redirects=True)
    zip_bytes.raise_for_status()
    check = client.get(checksum_url(url), follow_redirects=True)
    check.raise_for_status()
    if not verify(zip_bytes.content, check.text):
        raise ValueError(f"checksum mismatch for {url}")
    dest = local_path(url, root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(zip_bytes.content)
    tmp.replace(dest)
    return dest


def _csv_bytes(path: Path) -> bytes:
    with zipfile.ZipFile(path) as zf:
        return zf.read(zf.namelist()[0])


def read_funding_zip(path: Path) -> pl.DataFrame:
    """Funding rows as ts_ms and funding_rate."""
    df = pl.read_csv(io.BytesIO(_csv_bytes(path)))
    return df.select(
        pl.col("calc_time").cast(pl.Int64).alias("ts_ms"),
        pl.col("last_funding_rate").cast(pl.Float64).alias("funding_rate"),
    )


def read_klines_zip(path: Path) -> pl.DataFrame:
    """Klines with named columns. Files may or may not carry a header row."""
    names = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ]  # fmt: skip
    raw = _csv_bytes(path)
    has_header = raw[:1].isalpha()
    df = pl.read_csv(io.BytesIO(raw), has_header=has_header, new_columns=None if has_header else names)
    return df.rename(dict(zip(df.columns, names, strict=True)))
