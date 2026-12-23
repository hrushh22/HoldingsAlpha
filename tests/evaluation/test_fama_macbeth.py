from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from holdingsalpha.evaluation.fama_macbeth import fama_macbeth


def _panel(seed: int, n_periods: int = 120, n_assets: int = 200) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.repeat(np.arange(n_periods), n_assets)
    x1 = rng.normal(size=t.size)
    x2 = rng.normal(size=t.size)
    y = 0.02 + 0.5 * x1 - 0.25 * x2 + rng.normal(scale=0.5, size=t.size)
    return pl.DataFrame({"t": t, "y": y, "x1": x1, "x2": x2})


def test_recovers_known_betas() -> None:
    res = fama_macbeth(_panel(0), "y", ["x1", "x2"], "t", lags=3)
    means = dict(zip(res.summary["term"], res.summary["mean"], strict=True))
    assert means["x1"] == pytest.approx(0.5, abs=0.02)
    assert means["x2"] == pytest.approx(-0.25, abs=0.02)
    assert means["const"] == pytest.approx(0.02, abs=0.02)
    tstats = dict(zip(res.summary["term"], res.summary["t_stat"], strict=True))
    assert tstats["x1"] > 10
    assert tstats["x2"] < -5
    assert res.n_periods == 120
    assert 0.2 < res.avg_r2 < 0.6


def test_null_slope_is_insignificant() -> None:
    rng = np.random.default_rng(5)
    t = np.repeat(np.arange(100), 150)
    df = pl.DataFrame({"t": t, "y": rng.normal(size=t.size), "x": rng.normal(size=t.size)})
    res = fama_macbeth(df, "y", ["x"], "t")
    row = res.summary.filter(pl.col("term") == "x")
    assert abs(row["t_stat"][0]) < 3


def test_single_period_matches_numpy_ols() -> None:
    df = _panel(1, n_periods=1, n_assets=50)
    res = fama_macbeth(df, "y", ["x1", "x2"], "t", lags=0)
    x = np.column_stack([np.ones(50), df["x1"].to_numpy(), df["x2"].to_numpy()])
    beta, *_ = np.linalg.lstsq(x, df["y"].to_numpy(), rcond=None)
    np.testing.assert_allclose(res.slopes.select(["const", "x1", "x2"]).to_numpy()[0], beta)


def test_short_periods_are_skipped() -> None:
    df = pl.concat(
        [
            _panel(2, n_periods=5, n_assets=30),
            pl.DataFrame({"t": [99, 99], "y": [1.0, 2.0], "x1": [0.0, 1.0], "x2": [1.0, 0.0]}),
        ]
    )
    assert fama_macbeth(df, "y", ["x1", "x2"], "t").n_periods == 5
