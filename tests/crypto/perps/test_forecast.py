from __future__ import annotations

import numpy as np
import polars as pl
from statsmodels.tsa.ar_model import AutoReg

from holdingsalpha.crypto.perps.forecast import HAR, AutoRegression, Persistence, build_features, walk_forward


def _series(n: int = 400, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.0001 + 0.8 * y[t - 1] + rng.normal(scale=1e-4)
    return y


def test_ar_matches_statsmodels() -> None:
    y = _series()
    m = AutoRegression(3)
    m.fit(y)
    ref = AutoReg(y, lags=3, trend="c").fit()
    assert np.allclose(m.coef, ref.params, atol=1e-10)
    assert np.isclose(m.predict(y), ref.forecast(1)[0])


def test_har_recovers_ar1_dynamics_and_beats_persistence() -> None:
    y = _series(1500)
    errs = walk_forward(
        y, {"persist": Persistence(), "ar": AutoRegression(2), "har": HAR()}, initial=300, refit_every=50
    )
    rmse = {k: float(np.sqrt(np.mean(v**2))) for k, v in errs.items()}
    assert rmse["ar"] < rmse["persist"]
    assert rmse["har"] < rmse["persist"]
    assert all(len(v) == 1200 for v in errs.values())


def test_walk_forward_has_no_lookahead() -> None:
    y = _series(300)
    y2 = y.copy()
    y2[200:] += 1.0  # change the future only
    a = walk_forward(y, {"ar": AutoRegression(2), "har": HAR()}, initial=100, refit_every=10)
    b = walk_forward(y2, {"ar": AutoRegression(2), "har": HAR()}, initial=100, refit_every=10)
    # forecast = error + actual, so forecasts before the change are identical
    for name in a:
        fa = a[name] + y[100:]
        fb = b[name] + y2[100:]
        assert np.allclose(fa[:100], fb[:100])
        assert not np.allclose(fa[100:], fb[100:])


def test_features_use_only_past_rows() -> None:
    rng = np.random.default_rng(1)
    n = 60
    df = pl.DataFrame(
        {
            "ts_ms": np.arange(n) * 28_800_000,
            "funding_rate": rng.normal(size=n),
            "premium": rng.normal(size=n),
            "basis": rng.normal(size=n),
            "open_interest": rng.uniform(1, 2, n),
            "dispersion": rng.uniform(size=n),
        }
    )
    base = build_features(df)
    k = 40
    changed = df.with_columns(
        *[
            pl.when(pl.int_range(pl.len()) >= k).then(pl.col(c) + 100.0).otherwise(pl.col(c)).alias(c)
            for c in ("funding_rate", "premium", "basis", "open_interest", "dispersion")
        ]
    )
    alt = build_features(changed)
    feats = [c for c in base.columns if c not in ("ts_ms", "target")]
    assert base.head(k).select(feats).equals(alt.head(k).select(feats))
    assert not base.select(feats).equals(alt.select(feats))
    assert np.isclose(float(base["funding_lag1"][5]), float(df["funding_rate"][4]))
    assert np.isclose(
        float(base["oi_change_lag1"][5]),
        float(df["open_interest"].to_numpy()[4] / df["open_interest"].to_numpy()[3] - 1),
    )
    assert np.isclose(float(base["funding_mean3"][5]), float(np.mean(df["funding_rate"].to_numpy()[2:5])))
