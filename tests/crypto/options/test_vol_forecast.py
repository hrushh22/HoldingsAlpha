"""Tests for realised variance HAR-RV the variance risk premium and hedged PnL."""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from holdingsalpha.crypto.options import black76 as b
from holdingsalpha.crypto.options.hedged_pnl import delta_hedged_pnl
from holdingsalpha.crypto.options.realized import (
    bipower_variation,
    daily_realized_variance,
    fit_har_rv,
    har_rv_features,
    realized_variance,
)
from holdingsalpha.crypto.options.vrp import future_realized_variance, variance_from_vol_index, variance_risk_premium


def test_realized_variance_recovers_gbm_vol_and_bipower_ignores_jump() -> None:
    rng = np.random.default_rng(7)
    sigma, base = 0.6, 60.0
    n = 86_400 // 60 * 30
    dt = base / (365 * 86_400)
    r = rng.normal(0.0, sigma * np.sqrt(dt), n)
    prices = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    assert realized_variance(prices, base, 300.0) == pytest.approx(sigma**2, rel=0.1)
    jumped = prices.copy()
    jumped[n // 2 :] *= 1.15
    assert realized_variance(jumped, base) > 1.5 * realized_variance(prices, base)
    assert bipower_variation(jumped, base) == pytest.approx(bipower_variation(prices, base), rel=0.05)
    daily = daily_realized_variance(prices, base, 300.0)
    assert daily.size == 30 and daily.mean() == pytest.approx(sigma**2, rel=0.1)


def test_har_features_trailing_means() -> None:
    rv = np.arange(1.0, 41.0)
    f = har_rv_features(rv)
    assert np.isnan(f[28, 2]) and f[29, 2] == pytest.approx(np.mean(rv[:30]))
    assert f[10, 1] == pytest.approx(np.mean(rv[4:11])) and f[10, 0] == rv[10]


def test_har_rv_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(11)
    c, bd, bw, bm = 0.002, 0.3, 0.3, 0.3
    n = 30000
    rv = np.full(n, 0.01)
    for t in range(30, n - 1):
        w = rv[t - 6 : t + 1].mean()
        m = rv[t - 29 : t + 1].mean()
        rv[t + 1] = max(c + bd * rv[t] + bw * w + bm * m + rng.normal(0, 0.0015), 1e-6)
    fit = fit_har_rv(rv)
    np.testing.assert_allclose(fit.coef, [c, bd, bw, bm], atol=0.06)
    # independent check against statsmodels OLS
    feats = har_rv_features(rv)
    rows = np.arange(29, n - 1)
    ref = sm.OLS(rv[rows + 1], sm.add_constant(feats[rows])).fit()
    np.testing.assert_allclose(fit.coef, ref.params, atol=1e-9)
    assert np.isnan(fit.forecast[:29]).all() and np.isfinite(fit.forecast[29:]).all()
    assert fit.r2 > 0.3


def test_vrp_alignment_has_no_lookahead() -> None:
    rng = np.random.default_rng(2)
    iv = rng.uniform(0.2, 0.4, 60)
    rv = rng.uniform(0.1, 0.3, 60)
    h = 7
    base = variance_risk_premium(iv, rv, h)
    t = 20
    assert base[t] == pytest.approx(iv[t] - rv[t + 1 : t + 1 + h].mean())
    assert np.isnan(base[-h:]).all() and np.isfinite(base[:-h]).all()
    for day in range(0, t + 1):  # realised data up to the observation day must not matter
        bumped = rv.copy()
        bumped[day] += 5.0
        assert variance_risk_premium(iv, bumped, h)[t] == pytest.approx(base[t])
    bumped = rv.copy()
    bumped[t + 1] += 5.0
    assert variance_risk_premium(iv, bumped, h)[t] != pytest.approx(base[t])
    np.testing.assert_allclose(future_realized_variance(rv, 1)[:-1], rv[1:])
    assert variance_from_vol_index(50.0) == pytest.approx(0.25)


def _gbm(rng: np.random.Generator, s0: float, vol: float, t: np.ndarray) -> np.ndarray:
    dt = np.diff(t)
    z = rng.standard_normal(dt.size)
    return s0 * np.exp(np.concatenate([[0.0], np.cumsum(-0.5 * vol**2 * dt + vol * np.sqrt(dt) * z)]))


def test_hedged_pnl_near_zero_when_realised_equals_implied() -> None:
    rng = np.random.default_rng(42)
    expiry, vol, k = 30 / 365, 0.7, 100.0
    t = np.linspace(0.0, expiry, 241)
    iv = np.full(t.size, vol)
    pnl = []
    for _ in range(300):
        s = _gbm(rng, 100.0, vol, t)
        pnl.append(delta_hedged_pnl(t, s, iv, k, expiry, True).net)
    arr = np.asarray(pnl)
    se = arr.std(ddof=1) / np.sqrt(arr.size)
    premium = float(b.price(100.0, k, expiry, vol, True))
    assert abs(arr.mean()) < 4 * se
    assert arr.std() < 0.2 * premium  # hedging removed most of the directional risk


def test_attribution_sums_and_costs() -> None:
    rng = np.random.default_rng(3)
    expiry = 14 / 365
    t = np.linspace(0.0, expiry * 0.5, 61)
    s = _gbm(rng, 100.0, 0.5, t)
    iv = 0.5 + np.cumsum(rng.normal(0, 0.003, t.size))
    free = delta_hedged_pnl(t, s, iv, 100.0, expiry, False, quantity=-2.0)
    total = np.sum(free.theta + free.gamma + free.vega + free.residual)
    assert total == pytest.approx(free.gross)
    assert abs(free.vega.sum()) > 0
    assert abs(free.residual.sum()) < 0.5 * np.abs(free.vega).sum() + 0.5 * np.abs(free.gamma).sum()
    costly = delta_hedged_pnl(t, s, iv, 100.0, expiry, False, -2.0, hedge_cost_rate=5e-4, option_half_spread=0.02)
    assert costly.gross == pytest.approx(free.gross)
    assert costly.entry_cost > 0 and costly.exit_cost > 0 and costly.hedge_cost > 0
    assert costly.net < free.net
    at_expiry = delta_hedged_pnl(
        np.linspace(0, expiry, 20),
        _gbm(rng, 100.0, 0.5, np.linspace(0, expiry, 20)),
        np.full(20, 0.5),
        100.0,
        expiry,
        True,
        option_half_spread=0.02,
    )
    assert at_expiry.exit_cost == 0.0
