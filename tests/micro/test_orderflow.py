"""Synthetic checks of the M1 order flow pipeline."""

from __future__ import annotations

import numpy as np
import polars as pl

from holdingsalpha.crypto.micro import orderflow as of


def _book(ts: list[int], bid: list[float], bq: list[float], ask: list[float], aq: list[float]) -> pl.DataFrame:
    return pl.DataFrame({"ts": ts, "bid": bid, "bq": bq, "ask": ask, "aq": aq})


def _trades(ts: list[int], price: list[float], qty: list[float], side: list[float]) -> pl.DataFrame:
    return pl.DataFrame({"ts": ts, "price": price, "qty": qty, "side": side}, schema_overrides={"ts": pl.Int64})


def test_ofi_sign_on_known_sequence() -> None:
    # bid queue grows, then ask queue grows, then bid price ticks up, then ask price ticks down
    bid = np.array([100.0, 100.0, 100.0, 100.5, 100.5])
    bq = np.array([5.0, 8.0, 8.0, 2.0, 2.0])
    ask = np.array([101.0, 101.0, 101.0, 101.0, 100.75])
    aq = np.array([5.0, 5.0, 9.0, 9.0, 1.0])
    e = of.event_ofi(bid, bq, ask, aq)
    assert e[0] == 0.0
    np.testing.assert_allclose(e[1:], [3.0, -4.0, 2.0, -1.0])


def test_split_by_day_has_no_overlap() -> None:
    days = [f"2024-01-{d:02d}" for d in range(1, 31)][::-1]
    tr, va, te = of.split_days(days)
    assert (len(tr), len(va), len(te)) == (18, 6, 6)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    assert max(tr) < min(va) and max(va) < min(te)


def _day() -> tuple[pl.DataFrame, pl.DataFrame]:
    ts = list(range(0, 200_000, 50))
    rng = np.random.default_rng(0)
    mid = 100.0 + np.cumsum(rng.choice([-0.5, 0.0, 0.5], size=len(ts)))
    book = _book(
        ts, list(mid - 0.25), list(rng.uniform(1, 9, len(ts))), list(mid + 0.25), list(rng.uniform(1, 9, len(ts)))
    )
    tts = list(range(10, 200_000, 70))
    trades = _trades(tts, list(np.interp(tts, ts, mid)), [1.0] * len(tts), list(rng.choice([-1.0, 1.0], len(tts))))
    return book, trades


def test_targets_have_no_look_ahead() -> None:
    book, trades = _day()
    base = of.clock_frame(book, trades, 0, warmup_ms=1_000, horizons_s=(1,), fill_horizons_s=(1,), stride=1)
    t_cut = 50_000
    # change everything strictly after t_cut: features at t_cut must not move, the target must
    bumped = book.with_columns(
        pl.when(pl.col("ts") > t_cut).then(pl.col("bid") + 7).otherwise(pl.col("bid")).alias("bid"),
        pl.when(pl.col("ts") > t_cut).then(pl.col("ask") + 7).otherwise(pl.col("ask")).alias("ask"),
        pl.when(pl.col("ts") > t_cut).then(pl.col("bq") * 3).otherwise(pl.col("bq")).alias("bq"),
    )
    tr2 = trades.with_columns(pl.when(pl.col("ts") > t_cut).then(-pl.col("side")).otherwise(pl.col("side")))
    alt = of.clock_frame(bumped, tr2, 0, warmup_ms=1_000, horizons_s=(1,), fill_horizons_s=(1,), stride=1)
    a, b = base.filter(pl.col("ts") == t_cut), alt.filter(pl.col("ts") == t_cut)
    feats = [c for c in base.columns if not c.startswith(("dm_", "y_", "bid_", "ask_", "tmin_", "tmax_"))]
    for c in feats:
        assert a[c].to_list() == b[c].to_list(), c
    assert a["dm_1"].item() != b["dm_1"].item()
    assert b["y_1"].item() == 1


def test_target_matches_mid_h_seconds_later() -> None:
    book, trades = _day()
    f = of.clock_frame(book, trades, 0, warmup_ms=1_000, horizons_s=(1,), fill_horizons_s=(1,), stride=10)
    mid = ((book["bid"] + book["ask"]) / 2).to_numpy()
    ts = book["ts"].to_numpy()
    for row in f.head(20).iter_rows(named=True):
        later = mid[np.searchsorted(ts, row["ts"] + 1000, side="right") - 1]
        assert np.sign(later - row["mid"]) == row["y_1"]
        tw = trades.filter((pl.col("ts") > row["ts"]) & (pl.col("ts") <= row["ts"] + 1000))
        assert row["tmin_1"] == tw["price"].min()


def test_sequences_end_at_anchor() -> None:
    book, trades = _day()
    feats = of.event_features(book, trades)
    x, valid = of.sequences(book, feats, np.array([1_000, 10_025, 60_000], dtype=np.int64), length=40)
    assert valid.tolist() == [False, True, True]
    np.testing.assert_allclose(x[:, -1, 1], 0.0)
    np.testing.assert_allclose(x[0, :, 3], feats[161:201, 3], rtol=1e-3)
