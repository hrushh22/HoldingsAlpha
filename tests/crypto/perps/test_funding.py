from __future__ import annotations

import numpy as np
import polars as pl

from holdingsalpha.crypto.perps.funding import (
    HOUR_MS,
    add_annualised,
    align_to_settlements,
    annualise,
    funding_dispersion,
    parse_funding,
    to_common_grid,
)

T0 = 1_700_000_000_000 // (8 * HOUR_MS) * (8 * HOUR_MS)


def _frame() -> pl.DataFrame:
    rows = []
    for i in range(3):
        rows.append(("binance", "BTC", T0 + i * 8 * HOUR_MS + 5, 0.0001 * (i + 1)))  # a few ms of jitter
        rows.append(("okx", "BTC", T0 + i * 8 * HOUR_MS, 0.0002))
    for i in range(24):
        rows.append(("hyperliquid", "BTC", T0 + i * HOUR_MS + 30, 0.00001))
    return pl.DataFrame(rows, schema=["venue", "symbol", "ts_ms", "funding_rate"], orient="row")


def test_alignment_snaps_jitter_and_dedups() -> None:
    df = pl.concat([_frame(), _frame().head(1)])
    out = align_to_settlements(parse_funding(df))
    b = out.filter(pl.col("venue") == "binance")
    assert b["ts_ms"].to_list() == [T0 + i * 8 * HOUR_MS for i in range(3)]
    assert out.filter(pl.col("venue") == "hyperliquid").height == 24
    assert out.height == out.unique(subset=["venue", "symbol", "ts_ms"]).height


def test_annualise() -> None:
    assert np.isclose(annualise(np.array([0.0001]), 8.0)[0], 0.0001 * 1095)
    assert np.isclose(annualise(np.array([0.00001]), 1.0)[0], 0.00001 * 8760)
    assert np.isclose(annualise(np.array([0.0001]), 8.0, compound=True)[0], 1.0001**1095 - 1)
    out = add_annualised(_frame())
    hl = out.filter(pl.col("venue") == "hyperliquid")["annualised_funding"][0]
    assert np.isclose(hl, 0.00001 * 8760)


def test_common_grid_sums_hourly_into_eight_hour_windows() -> None:
    grid = to_common_grid(align_to_settlements(parse_funding(_frame())))
    hl = grid.filter(pl.col("venue") == "hyperliquid").sort("ts_ms")
    assert hl["ts_ms"].to_list() == [T0 + i * 8 * HOUR_MS for i in range(4)]
    assert np.allclose(hl["funding_rate"].to_numpy(), np.array([1, 8, 8, 7]) * 1e-5)


def test_dispersion() -> None:
    disp = funding_dispersion(align_to_settlements(parse_funding(_frame())))
    first = disp.sort("ts_ms").row(0, named=True)
    # window ending at T0: only the 00:00 settlement of binance and okx and the first hourly print of hyperliquid
    vals = np.array([0.0001, 0.0002, 0.00001])
    assert first["n_venues"] == 3
    assert np.isclose(first["std"], vals.std(ddof=1))
    assert np.isclose(first["range"], vals.max() - vals.min())
    assert np.isclose(first["mean"], vals.mean())
