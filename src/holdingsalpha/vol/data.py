"""Hourly realised variance from one minute klines."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import polars as pl

HOUR_MS = 3_600_000
MINUTE_MS = 60_000
MIN_MINUTES = 50
SCHEMA = {
    "ts": pl.Int64,
    "symbol": pl.Utf8,
    "rv": pl.Float64,
    "ret": pl.Float64,
    "n": pl.Int32,
    "qv": pl.Float64,
}


KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]  # fmt: skip


def read_klines(path: Path) -> pl.DataFrame:
    """Like binance_files.read_klines_zip but with a fixed float schema so early integer volumes parse."""
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    has_header = raw[:1].isalpha()
    schema: dict[str, pl.DataType] = {c: pl.Float64() for c in KLINE_COLS}
    schema["open_time"] = pl.Int64()
    schema["close_time"] = pl.Int64()
    df = pl.read_csv(io.BytesIO(raw), has_header=has_header, new_columns=KLINE_COLS, schema_overrides=schema)
    return df.rename(dict(zip(df.columns, KLINE_COLS, strict=True)))


def minute_frame(paths: list[Path]) -> pl.DataFrame:
    """Concatenate monthly zips into one minute frame with ts in ms, sorted and deduplicated."""
    frames = []
    for p in sorted(paths):
        df = read_klines(p).select(
            pl.col("open_time").cast(pl.Int64).alias("ts"),
            pl.col("open").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("quote_volume").cast(pl.Float64).alias("qv"),
        )
        frames.append(df)
    if not frames:
        return pl.DataFrame(schema={"ts": pl.Int64, "open": pl.Float64, "close": pl.Float64, "qv": pl.Float64})
    out = pl.concat(frames)
    # 2025+ files may carry microseconds
    us = pl.col("ts") > 10**14
    out = out.with_columns(pl.when(us).then(pl.col("ts") // 1000).otherwise(pl.col("ts")).alias("ts"))
    return out.unique("ts", keep="first").sort("ts")


def hourly_rv(minutes: pl.DataFrame, symbol: str, min_minutes: int = MIN_MINUTES) -> pl.DataFrame:
    """Hourly rv, return, minute count and quote volume.

    A minute return is the log close change from the previous minute and counts only when
    that minute is present. The hour return is the log of the last close over the first open.
    """
    m = minutes.filter((pl.col("close") > 0) & (pl.col("open") > 0)).sort("ts")
    m = m.with_columns(
        pl.when(pl.col("ts").diff() == MINUTE_MS)
        .then(pl.col("close").log() - pl.col("close").shift(1).log())
        .otherwise(None)
        .alias("r"),
        (pl.col("ts") // HOUR_MS * HOUR_MS).alias("hour"),
    )
    h = (
        m.group_by("hour")
        .agg(
            (pl.col("r") ** 2).sum().alias("rv"),
            (pl.col("close").last().log() - pl.col("open").first().log()).alias("ret"),
            pl.len().cast(pl.Int32).alias("n"),
            pl.col("qv").sum().alias("qv"),
        )
        .rename({"hour": "ts"})
        .filter(pl.col("n") >= min_minutes)
        .with_columns(pl.lit(symbol).alias("symbol"))
        .sort("ts")
    )
    return h.select([pl.col(k).cast(v) for k, v in SCHEMA.items()])


def symbol_zips(root: Path, symbol: str) -> list[Path]:
    return sorted((root / "futures" / "um" / "monthly" / "klines" / symbol / "1m").glob(f"{symbol}-1m-*.zip"))


def build_rv(root: Path, symbols: list[str]) -> pl.DataFrame:
    parts = [hourly_rv(minute_frame(symbol_zips(root, s)), s) for s in symbols]
    return pl.concat(parts).sort(["symbol", "ts"])


def load_rv(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path).sort(["symbol", "ts"])
