from __future__ import annotations

import numpy as np

from holdingsalpha.crypto.micro import market_making as mm


def test_reservation_and_spread_closed_forms() -> None:
    assert mm.reservation_price(100.0, 0.0, 0.1, 2.0, 1.0) == 100.0
    assert np.isclose(mm.reservation_price(100.0, 3.0, 0.1, 2.0, 0.5), 100.0 - 3 * 0.1 * 4 * 0.5)
    assert np.isclose(mm.optimal_spread(0.1, 2.0, 1.0, 1.5), 0.1 * 4 + 20 * np.log(1 + 0.1 / 1.5))
    # as risk aversion goes to zero the spread approaches 2 / k
    assert np.isclose(mm.optimal_spread(1e-6, 0.0, 1.0, 1.5), 2 / 1.5, rtol=1e-4)
    bid, ask = mm.optimal_quotes(100.0, 2.0, 0.1, 1.0, 1.0, 1.5)
    assert bid < 100.0 - 0.2 and np.isclose((bid + ask) / 2, 100.0 - 0.2)


def test_infinite_horizon_skews_against_inventory() -> None:
    b0, a0 = mm.infinite_horizon_deltas(0.0, 0.1, 1.0, 140.0, 1.5)
    assert np.isclose(b0, a0)
    b, a = mm.infinite_horizon_deltas(3.0, 0.1, 1.0, 140.0, 1.5)
    assert b > a  # long inventory: bid further from the mid, ask closer


def test_fill_intensity_mle_recovers_parameters() -> None:
    rng = np.random.default_rng(0)
    n = 20_000
    delta = rng.uniform(0.0, 2.0, n)
    tau = rng.uniform(0.2, 1.0, n)
    lam = 3.0 * np.exp(-1.5 * delta)
    filled = rng.uniform(size=n) < 1 - np.exp(-lam * tau)
    fit = mm.fit_fill_intensity(delta, filled, tau)
    assert abs(fit.a - 3.0) < 0.2
    assert abs(fit.k - 1.5) < 0.1
    assert np.isclose(fit.rate(0.0), fit.a)


def test_as_quoter_has_lower_inventory_variance_than_fixed_spread() -> None:
    a, k, gamma, sigma, horizon = 40.0, 1.5, 1.0, 1.0, 1.0
    grid = np.linspace(0.0, horizon, 2001)
    spread_half = mm.optimal_spread(gamma, sigma, horizon / 2, k) / 2
    var_as, var_fixed = [], []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        mid = 100.0 + np.concatenate([[0.0], np.cumsum(rng.normal(scale=sigma * np.sqrt(horizon / 2000), size=2000))])
        times, sides, depths = mm.generate_arrivals(rng, horizon, a, k)
        r_as = mm.simulate_quoter(grid, mid, times, sides, depths, mm.as_quoter(gamma, sigma, horizon, k))
        r_fx = mm.simulate_quoter(grid, mid, times, sides, depths, mm.fixed_quoter(spread_half))
        var_as.append(np.var(r_as.inventory))
        var_fixed.append(np.var(r_fx.inventory))
        assert len(r_as.fill_times) > 10
        assert np.isclose(r_as.final_pnl, r_as.cash[-1] + r_as.final_inventory * mid[-1])
    assert np.mean(var_as) < np.mean(var_fixed)


def test_simulator_fill_rules() -> None:
    grid = np.array([0.0, 10.0])
    mid = np.array([100.0, 100.0])
    t = np.array([1.0, 2.0, 3.0])
    sides = np.array([-1, 1, 1], dtype=np.int64)
    depths = np.array([0.6, 0.4, 0.6])
    res = mm.simulate_quoter(grid, mid, t, sides, depths, mm.fixed_quoter(0.5))
    assert list(res.fill_sides) == [1, -1]  # second order too shallow to reach the ask
    assert np.allclose(res.fill_prices, [99.5, 100.5])
    assert res.final_inventory == 0.0 and np.isclose(res.final_pnl, 1.0)
