from __future__ import annotations

import math

import numpy as np
from scipy import stats

from holdingsalpha.portfolio.risk import (
    christoffersen_cc,
    christoffersen_independence,
    drawdown_series,
    factor_exposure,
    historical_es,
    historical_var,
    kupiec_pof,
    max_drawdown,
    parametric_es,
    parametric_var,
)


def test_normal_var_es_close_to_historical() -> None:
    r = np.random.default_rng(0).normal(0.0005, 0.01, 200_000)
    assert abs(historical_var(r, 0.01) - parametric_var(0.0005, 0.01, 0.01)) < 5e-4
    assert abs(historical_es(r, 0.01) - parametric_es(0.0005, 0.01, 0.01)) < 5e-4
    assert parametric_es(0, 1, 0.025) > parametric_var(0, 1, 0.025)


def test_kupiec_hand_example() -> None:
    hits = np.zeros(100, dtype=bool)
    hits[:5] = True
    p = 0.05
    ll0 = 95 * math.log(0.95) + 5 * math.log(0.05)
    assert math.isclose(kupiec_pof(hits, p).statistic, 0.0, abs_tol=1e-12)
    hits[:2] = False
    n, x = 100, 3
    ll0 = (n - x) * math.log(1 - p) + x * math.log(p)
    ll1 = (n - x) * math.log(1 - x / n) + x * math.log(x / n)
    res = kupiec_pof(hits, p)
    assert math.isclose(res.statistic, -2 * (ll0 - ll1))
    assert math.isclose(res.pvalue, stats.chi2.sf(res.statistic, 1))
    assert ll0 < 0 and ll1 < 0


def test_christoffersen_hand_example() -> None:
    hits = np.array([0, 0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=bool)
    # transitions: n00=5 n01=2 n10=2 n11=0
    ll0 = 7 * math.log(7 / 9) + 2 * math.log(2 / 9)
    ll1 = 5 * math.log(5 / 7) + 2 * math.log(2 / 7)
    ind = christoffersen_independence(hits)
    assert math.isclose(ind.statistic, -2 * (ll0 - ll1))
    cc = christoffersen_cc(hits, 0.1)
    assert math.isclose(cc.statistic, kupiec_pof(hits, 0.1).statistic + ind.statistic)
    assert math.isclose(cc.pvalue, stats.chi2.sf(cc.statistic, 2))


def test_christoffersen_independence_zero_when_transitions_equal() -> None:
    hits = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0], dtype=bool)
    assert math.isclose(christoffersen_independence(hits).statistic, 0.0, abs_tol=1e-12)


def test_drawdown() -> None:
    r = np.array([0.1, -0.2, 0.05, 0.3])
    dd = drawdown_series(r)
    assert np.isclose(dd[1], 0.88 / 1.1 - 1.0)
    assert np.isclose(max_drawdown(r), 1 - 0.88 / 1.1)
    assert dd.max() <= 0.0


def test_factor_exposure_matches_statsmodels() -> None:
    import statsmodels.api as sm

    rng = np.random.default_rng(2)
    f = rng.normal(size=(250, 3))
    y = 0.001 + f @ np.array([1.0, -0.5, 0.2]) + rng.normal(scale=0.5, size=250)
    fit = factor_exposure(y, f)
    ref = sm.OLS(y, sm.add_constant(f)).fit()
    assert np.allclose(np.r_[fit.alpha, fit.betas], ref.params)
    assert np.allclose(fit.tstats, ref.tvalues[1:])
    assert np.isclose(fit.r2, ref.rsquared)
