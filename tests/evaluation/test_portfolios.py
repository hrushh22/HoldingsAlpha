from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from holdingsalpha.evaluation.portfolios import factor_alpha, quantile_portfolios


def test_buckets_equal_weight() -> None:
    df = pl.DataFrame({"t": [0] * 10, "s": list(range(10)), "r": [float(i) for i in range(10)]})
    out = quantile_portfolios(df, "s", "r", "t", q=5)
    assert out.columns == ["t", "q1", "q2", "q3", "q4", "q5", "long_short"]
    assert out.row(0)[1:] == pytest.approx((0.5, 2.5, 4.5, 6.5, 8.5, 8.0))


def test_value_weighted_bucket() -> None:
    df = pl.DataFrame({"t": [0] * 4, "s": [1, 2, 3, 4], "r": [0.0, 0.0, 0.1, 0.3], "w": [1.0, 1.0, 1.0, 3.0]})
    out = quantile_portfolios(df, "s", "r", "t", q=2, weight_col="w")
    assert out["q2"][0] == pytest.approx((0.1 + 0.9) / 4)
    assert out["q1"][0] == pytest.approx(0.0)


def test_long_short_positive_for_informative_signal() -> None:
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(50), 100)
    s = rng.normal(size=t.size)
    r = 0.01 * s + rng.normal(scale=0.02, size=t.size)
    out = quantile_portfolios(pl.DataFrame({"t": t, "s": s, "r": r}), "s", "r", "t", q=10)
    mean_ls = float(out["long_short"].mean())  # type: ignore[arg-type]
    assert mean_ls > 0.01
    assert out.height == 50


def test_small_cross_sections_dropped() -> None:
    df = pl.DataFrame({"t": [0, 0, 1, 1, 1, 1], "s": [1, 2, 1, 2, 3, 4], "r": [0.0] * 6})
    assert quantile_portfolios(df, "s", "r", "t", q=4).height == 1


def test_factor_alpha_matches_statsmodels() -> None:
    rng = np.random.default_rng(2)
    f = rng.normal(scale=0.04, size=(240, 3))
    r = 0.004 + f @ np.array([1.1, 0.3, -0.2]) + rng.normal(scale=0.01, size=240)
    res = factor_alpha(r, f, lags=4)
    fit = sm.OLS(r, sm.add_constant(f)).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    assert res.alpha == pytest.approx(float(fit.params[0]))
    assert res.alpha_tstat == pytest.approx(float(fit.tvalues[0]), rel=1e-8)
    np.testing.assert_allclose(res.betas, fit.params[1:])
    np.testing.assert_allclose(res.beta_tstats, fit.tvalues[1:], rtol=1e-8)
    assert res.n_obs == 240
