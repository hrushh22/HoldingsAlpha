from __future__ import annotations

import math

import numpy as np
import pytest

from holdingsalpha.crypto.defi import hedged_lp


def gbm(seed: int, sigma: float, n: int, dt: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = rng.normal(-0.5 * sigma**2 * dt, sigma * math.sqrt(dt), n)
    return np.asarray(2000.0 * np.exp(np.concatenate([[0.0], np.cumsum(r)])), dtype=np.float64)


def test_total_is_sum_of_parts_and_break_even_zeroes_pnl() -> None:
    dt = 1 / 365 / 24
    prices = gbm(1, 0.7, 24 * 60, dt)
    res = hedged_lp.simulate_hedged_lp(prices, dt, 100_000, 1600, 2500, 0.2, 0.05, 0.02)
    assert res.total == pytest.approx(res.lp_value_pnl + res.fees + res.hedge_pnl - res.funding_cost - res.trading_cost)
    be = hedged_lp.simulate_hedged_lp(prices, dt, 100_000, 1600, 2500, res.break_even_fee_rate, 0.05, 0.02)
    assert be.total == pytest.approx(0.0, abs=1e-6)


def test_fees_linear_in_fee_rate() -> None:
    dt = 1 / 365 / 24
    prices = gbm(2, 0.5, 500, dt)
    a = hedged_lp.simulate_hedged_lp(prices, dt, 1e5, 1500, 2600, 0.1)
    b = hedged_lp.simulate_hedged_lp(prices, dt, 1e5, 1500, 2600, 0.2)
    assert b.fees == pytest.approx(2 * a.fees)
    assert a.break_even_fee_rate == pytest.approx(b.break_even_fee_rate)


def test_perfect_hedge_removes_first_order_exposure() -> None:
    dt = 1 / 365 / 24
    prices = gbm(3, 0.6, 24 * 30, dt)
    res = hedged_lp.simulate_hedged_lp(prices, dt, 1e5, 1000, 4000, 0.0, 0.0, 0.0001, 0.0)
    # a tight hedge leaves only the gamma cost, far below the unhedged position move
    assert abs(res.lp_value_pnl) > 5000
    assert abs(res.lp_value_pnl + res.hedge_pnl) < 0.2 * abs(res.lp_value_pnl)


def test_funding_sign_and_validation() -> None:
    dt = 1 / 365 / 24
    prices = np.full(100, 2000.0)
    pos = hedged_lp.simulate_hedged_lp(prices, dt, 1e5, 1500, 2600, 0.0, 0.3, 0.05, 0.0)
    neg = hedged_lp.simulate_hedged_lp(prices, dt, 1e5, 1500, 2600, 0.0, -0.3, 0.05, 0.0)
    assert pos.funding_cost < 0 < neg.funding_cost
    with pytest.raises(ValueError):
        hedged_lp.simulate_hedged_lp(prices, dt, 1e5, 2100, 2600, 0.0)
