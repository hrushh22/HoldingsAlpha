"""Aligned eight hour panel of perpetual futures bars and funding for a basket of symbols."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.crypto.perps import binance_files as bf

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"]
BAR_MS = 8 * 3600 * 1000


def _read_all(folder: Path, reader: str) -> pl.DataFrame:
    fn = bf.read_klines_zip if reader == "klines" else bf.read_funding_zip
    frames = [fn(p) for p in sorted(folder.glob("*.zip"))]
    return pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame()


def load_symbol(root: Path, symbol: str) -> pl.DataFrame:
    """Bars with open_time, close, volume and the funding rate that settles at the end of the bar."""
    k = _read_all(root / "futures/um/monthly/klines" / symbol / "8h", "klines")
    if k.is_empty():
        return k
    k = k.select(
        pl.col("open_time").cast(pl.Int64).alias("ts"),
        pl.col("close").cast(pl.Float64),
        pl.col("quote_volume").cast(pl.Float64).alias("qv"),
    ).with_columns(pl.when(pl.col("ts") > 10**14).then(pl.col("ts") // 1000).otherwise(pl.col("ts")).alias("ts"))
    f = _read_all(root / "futures/um/monthly/fundingRate" / symbol, "funding")
    if f.is_empty():
        return k.with_columns(pl.lit(0.0).alias("funding"))
    f = (
        f.with_columns(
            (pl.col("ts_ms") // BAR_MS * BAR_MS).alias("ts"),
        )
        .group_by("ts")
        .agg(pl.col("funding_rate").sum().alias("funding"))
    )
    return k.join(f, on="ts", how="left").with_columns(pl.col("funding").fill_null(0.0)).sort("ts").unique("ts")


class Panel:
    """Close prices, funding and volume as arrays aligned on one time axis. Missing bars are NaN."""

    def __init__(self, root: Path, symbols: list[str] | None = None) -> None:
        self.symbols = list(symbols or SYMBOLS)
        frames = {s: load_symbol(root, s) for s in self.symbols}
        self.symbols = [s for s in self.symbols if not frames[s].is_empty()]
        ts = sorted(set().union(*[set(frames[s]["ts"].to_list()) for s in self.symbols]))
        self.ts = np.array(ts, dtype=np.int64)
        idx = {t: i for i, t in enumerate(ts)}
        n, m = len(ts), len(self.symbols)
        self.close = np.full((n, m), np.nan)
        self.funding = np.zeros((n, m))
        self.qv = np.full((n, m), np.nan)
        for j, s in enumerate(self.symbols):
            f = frames[s]
            rows = [idx[t] for t in f["ts"].to_list()]
            self.close[rows, j] = f["close"].to_numpy()
            self.funding[rows, j] = f["funding"].to_numpy()
            self.qv[rows, j] = f["qv"].to_numpy()
        self.ret = np.vstack([np.full((1, m), np.nan), self.close[1:] / self.close[:-1] - 1])

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path, ts=self.ts, close=self.close, funding=self.funding, qv=self.qv, symbols=np.array(self.symbols)
        )

    @classmethod
    def load(cls, path: Path) -> Panel:
        z = np.load(path)
        p = object.__new__(cls)
        p.symbols = [str(x) for x in z["symbols"]]
        p.ts, p.close, p.funding, p.qv = z["ts"], z["close"], z["funding"], z["qv"]
        p.ret = np.vstack([np.full((1, p.close.shape[1]), np.nan), p.close[1:] / p.close[:-1] - 1])
        return p

    def __len__(self) -> int:
        return len(self.ts)
