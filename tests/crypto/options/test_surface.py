"""Tests for SVI SSVI and static arbitrage counting."""

from __future__ import annotations

import numpy as np

from holdingsalpha.crypto.options import arbitrage as arb
from holdingsalpha.crypto.options import black76 as b
from holdingsalpha.crypto.options.ssvi import (
    calendar_arbitrage_check,
    fit_ssvi,
    ssvi_conditions_hold,
    ssvi_g,
    ssvi_total_variance,
)
from holdingsalpha.crypto.options.svi import (
    SVIParams,
    durrleman_g,
    fit_svi,
    svi_butterfly_violations,
    svi_derivatives,
    svi_total_variance,
)

TRUE = SVIParams(a=0.02, b=0.15, rho=-0.4, m=0.03, sigma=0.2)


def test_svi_derivatives_match_finite_differences() -> None:
    k = np.linspace(-0.8, 0.8, 9)
    h = 1e-5
    _, w1, w2 = svi_derivatives(k, TRUE)
    up, dn, mid = svi_total_variance(k + h, TRUE), svi_total_variance(k - h, TRUE), svi_total_variance(k, TRUE)
    np.testing.assert_allclose(w1, (up - dn) / (2 * h), atol=1e-8)
    np.testing.assert_allclose(w2, (up - 2 * mid + dn) / h**2, atol=1e-4)


def test_svi_fit_recovers_known_parameters() -> None:
    rng = np.random.default_rng(1)
    k = np.linspace(-0.7, 0.7, 31)
    w = svi_total_variance(k, TRUE) + rng.normal(0.0, 2e-5, k.size)
    fit = fit_svi(k, w, seed=3)
    fine = np.linspace(-0.7, 0.7, 200)
    err = np.abs(svi_total_variance(fine, fit) - svi_total_variance(fine, TRUE))
    assert err.max() < 5e-4
    assert fit.b >= 0 and abs(fit.rho) < 1 and fit.sigma > 0 and fit.min_variance() >= -1e-9
    assert abs(fit.rho - TRUE.rho) < 0.1 and abs(fit.b - TRUE.b) < 0.03


def test_durrleman_detects_butterfly_arbitrage() -> None:
    k = np.linspace(-1.5, 1.5, 301)
    assert svi_butterfly_violations(k, TRUE).size == 0
    # a very sharp wing parameterisation violates g >= 0
    bad = SVIParams(a=0.0, b=2.0, rho=0.95, m=0.0, sigma=0.01)
    assert svi_butterfly_violations(k, bad).size > 0
    # flat variance has g = 1 exactly
    assert float(durrleman_g(0.0, 0.04, 0.0, 0.0)) == 1.0


def _synthetic_surface() -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(5)
    t = np.array([7, 30, 90, 180]) / 365.0
    theta = 0.55**2 * t
    ks = [np.linspace(-0.6, 0.6, 25) for _ in t]
    ws = [
        ssvi_total_variance(k, th, -0.35, 0.9, 0.35) + rng.normal(0, 1e-5, k.size)
        for k, th in zip(ks, theta, strict=True)
    ]
    return ks, ws, t


def test_ssvi_fit_passes_own_arbitrage_checks() -> None:
    ks, ws, t = _synthetic_surface()
    fit = fit_ssvi(ks, ws, t)
    assert ssvi_conditions_hold(fit.theta, fit.rho, fit.eta, fit.gamma)
    grid = np.linspace(-1.5, 1.5, 121)
    for th in fit.theta:
        assert np.all(ssvi_g(grid, th, fit.rho, fit.eta, fit.gamma) >= -1e-9)
    surface = fit.total_variance(grid)
    assert not calendar_arbitrage_check(grid, surface).any()
    for k, w, th in zip(ks, ws, fit.theta, strict=True):
        model = ssvi_total_variance(k, th, fit.rho, fit.eta, fit.gamma)
        assert np.max(np.abs(model - w)) < 2e-3


def test_ssvi_g_matches_numeric_derivatives() -> None:
    k = np.linspace(-0.5, 0.5, 7)
    th, rho, eta, gam, h = 0.08, -0.3, 0.8, 0.4, 1e-5
    up, dn, mid = (ssvi_total_variance(k + s, th, rho, eta, gam) for s in (h, -h, 0.0))
    ref = durrleman_g(k, mid, (up - dn) / (2 * h), (up - 2 * mid + dn) / h**2)
    np.testing.assert_allclose(ssvi_g(k, th, rho, eta, gam), ref, atol=1e-4)


def test_calendar_check_flags_decreasing_variance() -> None:
    k = np.linspace(-0.2, 0.2, 5)
    w = np.vstack([np.full(5, 0.04), np.full(5, 0.05), np.array([0.06, 0.06, 0.04, 0.06, 0.06])])
    flags = calendar_arbitrage_check(k, w)
    assert flags.shape == (2, 5)
    assert not flags[0].any() and flags[1].tolist() == [False, False, True, False, False]


def test_raw_quote_violations_counted() -> None:
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    sigma = 0.5
    calls = b.price(100.0, strikes, 0.25, sigma, True)
    puts = b.price(100.0, strikes, 0.25, sigma, False)
    clean = arb.count_chain_violations(strikes, calls, puts, 100.0, tol=1e-9)
    assert (clean.parity, clean.monotonic, clean.butterfly) == (0, 0, 0)
    bad = calls.copy()
    bad[2] += 8.0  # bump a middle quote
    counts = arb.count_chain_violations(strikes, bad, puts, 100.0, tol=1e-9)
    assert counts.parity == 1 and counts.monotonic >= 1 and counts.butterfly >= 1


def test_calendar_spread_violations_from_raw_slices() -> None:
    k1 = np.linspace(-0.3, 0.3, 7)
    k2 = np.linspace(-0.2, 0.4, 7)
    w1 = np.full(7, 0.05)
    w2 = np.full(7, 0.04)
    flags = arb.calendar_spread_violations([k1, k2], [w1, w2], np.linspace(-0.4, 0.5, 10))
    inside = (np.linspace(-0.4, 0.5, 10) >= -0.2) & (np.linspace(-0.4, 0.5, 10) <= 0.3)
    assert flags[0].tolist() == inside.tolist()
