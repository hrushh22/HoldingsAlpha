"""Order flow features and targets from Binance bookTicker and aggTrades files (study M1).

Book state at clock time t is the last update with transaction time at or before t. Past windows
use data in (t - w, t] and targets use the mid at t + h, so features never see the future.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from holdingsalpha.crypto.micro.features import order_flow_imbalance, queue_imbalance

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

WINDOWS_MS: tuple[int, ...] = (100, 500, 1_000, 5_000, 10_000, 30_000)
HORIZONS_S: tuple[int, ...] = (1, 5, 10, 60)
SEQ_FEATURES: tuple[str, ...] = (
    "dmid_bps", "rel_mid_bps", "spread_bps", "log_bq", "log_aq", "qi", "ofi_norm", "log_dt", "trade_sv",
)  # fmt: skip
DAY_MS = 86_400_000


def _csv(path: Path) -> bytes:
    with zipfile.ZipFile(path) as zf:
        return zf.read(zf.namelist()[0])


def read_book_zip(path: Path) -> pl.DataFrame:
    """Best bid and ask updates as ts, bid, bq, ask, aq sorted in exchange order."""
    df = pl.read_csv(io.BytesIO(_csv(path)))
    return (
        df.select(
            pl.col("transaction_time").cast(pl.Int64).alias("ts"),
            pl.col("update_id").cast(pl.Int64).alias("uid"),
            pl.col("best_bid_price").cast(pl.Float64).alias("bid"),
            pl.col("best_bid_qty").cast(pl.Float64).alias("bq"),
            pl.col("best_ask_price").cast(pl.Float64).alias("ask"),
            pl.col("best_ask_qty").cast(pl.Float64).alias("aq"),
        )
        .sort("ts", "uid")
        .drop("uid")
    )


def read_trades_zip(path: Path) -> pl.DataFrame:
    """Aggregated trades as ts, price, qty and side (+1 when the taker bought)."""
    df = pl.read_csv(io.BytesIO(_csv(path)))
    maker = pl.col("is_buyer_maker").cast(pl.Utf8).str.to_lowercase() == "true"
    return df.select(
        pl.col("transact_time").cast(pl.Int64).alias("ts"),
        pl.col("price").cast(pl.Float64),
        pl.col("quantity").cast(pl.Float64).alias("qty"),
        pl.when(maker).then(-1.0).otherwise(1.0).alias("side"),
    ).sort("ts")


def event_ofi(bid: F64, bq: F64, ask: F64, aq: F64) -> F64:
    """CKS order flow imbalance per event, zero for the first event."""
    return np.concatenate([[0.0], order_flow_imbalance(bid, bq, ask, aq)])


def asof_index(ts: I64, t: I64) -> I64:
    """Index of the last ts at or before each t, minus one when there is none."""
    return np.searchsorted(ts, t, side="right").astype(np.int64) - 1


def split_days(days: Sequence[str], train: float = 0.6, val: float = 0.2) -> tuple[list[str], list[str], list[str]]:
    """Chronological split by whole day: first train share, next val share, rest test."""
    d = sorted(days)
    n_tr = int(round(train * len(d)))
    n_va = int(round((train + val) * len(d))) - n_tr
    return d[:n_tr], d[n_tr : n_tr + n_va], d[n_tr + n_va :]


def _future_extreme(values: F64, horizon: int, fn: str) -> F64:
    """Min or max of values[k + 1 .. k + horizon] for each k, padding past the end."""
    pad = np.inf if fn == "min" else -np.inf
    s = pl.Series(np.concatenate([values, np.full(horizon, pad)]))
    roll = (s.rolling_min if fn == "min" else s.rolling_max)(window_size=horizon, min_samples=1).to_numpy()
    return np.asarray(roll[horizon : horizon + len(values)], dtype=np.float64)


def clock_frame(
    book: pl.DataFrame,
    trades: pl.DataFrame,
    day_start_ms: int,
    step_ms: int = 100,
    stride: int = 10,
    windows_ms: Sequence[int] = WINDOWS_MS,
    horizons_s: Sequence[int] = HORIZONS_S,
    warmup_ms: int = 30_000,
    fill_horizons_s: Sequence[int] = (5, 10, 60),
) -> pl.DataFrame:
    """Features, targets and trading columns on a 100 ms clock, kept every stride steps."""
    ts = book["ts"].to_numpy().astype(np.int64)
    bid, bq = book["bid"].to_numpy(), book["bq"].to_numpy()
    ask, aq = book["ask"].to_numpy(), book["aq"].to_numpy()
    mid = (bid + ask) / 2.0
    cofi = np.cumsum(event_ofi(bid, bq, ask, aq))
    tts = trades["ts"].to_numpy().astype(np.int64)
    sv = trades["side"].to_numpy() * trades["qty"].to_numpy()
    csv_ = np.concatenate([[0.0], np.cumsum(sv)])
    max_h = max(horizons_s) * 1000

    n_steps = DAY_MS // step_ms
    grid = day_start_ms + np.arange(n_steps, dtype=np.int64) * step_ms
    i_now = asof_index(ts, grid)
    tr_now = np.searchsorted(tts, grid, side="right")

    # bin m holds trades in (grid[m-1], grid[m]] so the future window of k is bins k+1 .. k+H
    tbin = np.ceil((tts - day_start_ms) / step_ms).astype(np.int64)
    ok = (tbin >= 0) & (tbin < n_steps)
    bin_min = np.full(n_steps, np.inf)
    bin_max = np.full(n_steps, -np.inf)
    np.minimum.at(bin_min, tbin[ok], trades["price"].to_numpy()[ok])
    np.maximum.at(bin_max, tbin[ok], trades["price"].to_numpy()[ok])

    keep = np.arange(0, n_steps, stride)
    keep = keep[(grid[keep] - day_start_ms >= warmup_ms) & (grid[keep] + max_h < day_start_ms + DAY_MS)]
    keep = keep[i_now[keep] >= 0]
    t = grid[keep]
    i = i_now[keep]
    cols: dict[str, NDArray[np.float64] | I64] = {"ts": t}
    cols["bid"], cols["ask"], cols["mid"] = bid[i], ask[i], mid[i]
    cols["spread_bps"] = (ask[i] - bid[i]) / mid[i] * 1e4
    cols["qi"] = queue_imbalance(bq[i], aq[i])
    cols["log_depth"] = np.log1p(bq[i] + aq[i])
    cols["micro_bps"] = ((ask[i] * bq[i] + bid[i] * aq[i]) / (bq[i] + aq[i]) / mid[i] - 1.0) * 1e4
    cols["age_ms"] = (t - ts[i]).astype(np.float64)
    tr_t = tr_now[keep]
    for w in windows_ms:
        j = asof_index(ts, t - w)
        jj = np.maximum(j, 0)
        cols[f"ofi_{w}"] = cofi[i] - np.where(j >= 0, cofi[jj], 0.0)
        cols[f"nev_{w}"] = (i - j).astype(np.float64)
        cols[f"ret_{w}"] = np.where(j >= 0, (mid[i] / mid[jj] - 1.0) * 1e4, 0.0)
        tr_w = np.searchsorted(tts, t - w, side="right")
        cols[f"tsv_{w}"] = csv_[tr_t] - csv_[tr_w]
        cols[f"ntr_{w}"] = (tr_t - tr_w).astype(np.float64)
    for h in horizons_s:
        k = asof_index(ts, t + h * 1000)
        cols[f"dm_{h}"] = (mid[k] / mid[i] - 1.0) * 1e4
        cols[f"y_{h}"] = np.sign(mid[k] - mid[i]).astype(np.int64)
        cols[f"bid_{h}"], cols[f"ask_{h}"] = bid[k], ask[k]
    for h in fill_horizons_s:
        steps = h * 1000 // step_ms
        cols[f"tmin_{h}"] = _future_extreme(bin_min, steps, "min")[keep]
        cols[f"tmax_{h}"] = _future_extreme(bin_max, steps, "max")[keep]
    return pl.DataFrame(cols)


def event_features(book: pl.DataFrame, trades: pl.DataFrame) -> NDArray[np.float32]:
    """Per event inputs for the sequence models; rel_mid_bps is filled in per window later."""
    ts = book["ts"].to_numpy().astype(np.int64)
    bid, bq = book["bid"].to_numpy(), book["bq"].to_numpy()
    ask, aq = book["ask"].to_numpy(), book["aq"].to_numpy()
    mid = (bid + ask) / 2.0
    ofi = event_ofi(bid, bq, ask, aq)
    tts = trades["ts"].to_numpy().astype(np.int64)
    csv_ = np.concatenate([[0.0], np.cumsum(trades["side"].to_numpy() * trades["qty"].to_numpy())])
    cnt = np.searchsorted(tts, ts, side="right")
    tsv = np.diff(csv_[cnt], prepend=csv_[cnt[0]])
    out = np.zeros((len(ts), len(SEQ_FEATURES)), dtype=np.float32)
    out[:, 0] = np.diff(mid, prepend=mid[0]) / mid * 1e4
    out[:, 2] = (ask - bid) / mid * 1e4
    out[:, 3] = np.log1p(bq)
    out[:, 4] = np.log1p(aq)
    out[:, 5] = queue_imbalance(bq, aq)
    out[:, 6] = ofi / np.maximum(bq + aq, 1e-12)
    out[:, 7] = np.log1p(np.diff(ts, prepend=ts[0]).astype(np.float64))
    out[:, 8] = np.sign(tsv) * np.log1p(np.abs(tsv))
    return out


def sequences(
    book: pl.DataFrame, feats: NDArray[np.float32], anchors_ms: I64, length: int = 100
) -> tuple[NDArray[np.float16], NDArray[np.bool_]]:
    """Windows of the last length events at or before each anchor, plus a mask of valid anchors."""
    ts = book["ts"].to_numpy().astype(np.int64)
    mid = ((book["bid"].to_numpy() + book["ask"].to_numpy()) / 2.0).astype(np.float64)
    end = asof_index(ts, anchors_ms)
    valid = end >= length - 1
    idx = end[valid, None] - np.arange(length - 1, -1, -1)[None, :]
    win = feats[idx].copy()
    win[:, :, 1] = ((mid[idx] / mid[end[valid], None]) - 1.0) * 1e4
    return win.astype(np.float16), valid
