from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from holdingsalpha.crypto.defi import lvr, univ3


def test_rate_matches_x_prime_formula_constant_product() -> None:
    liq, p, sigma = 3.0, 4.0, 0.7
    # x(P) = L / sqrt(P) so |x'| = L / (2 P^1.5)
    slope = liq / (2 * p**1.5)
    value = 2 * liq * math.sqrt(p)
    assert lvr.lvr_rate(sigma, p, slope) == pytest.approx(lvr.lvr_rate_constant_product(sigma, value))


def test_concentrated_rate_matches_numeric_slope() -> None:
    liq, p, sigma = 5.0, 1.5, 0.6
    pa, pb = 1.0, 4.0
    h = 1e-6

    def risky(price: float) -> float:
        return univ3.amounts_from_liquidity(liq, math.sqrt(price), math.sqrt(pa), math.sqrt(pb))[0]

    slope = (risky(p + h) - risky(p - h)) / (2 * h)
    assert lvr.lvr_rate_concentrated(sigma, liq, p, pa, pb) == pytest.approx(lvr.lvr_rate(sigma, p, slope), rel=1e-6)
    assert lvr.lvr_rate_concentrated(sigma, liq, 5.0, pa, pb) == 0.0


def test_constant_product_closed_form_against_simulation() -> None:
    rng = np.random.default_rng(7)
    sigma, horizon, steps, paths = 0.8, 1.0, 400, 600
    liq, p0 = 1.0, 1.0
    dt = horizon / steps
    z = rng.standard_normal((paths, steps))
    logp = np.cumsum((-0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z, axis=1)
    price = p0 * np.exp(np.concatenate([np.zeros((paths, 1)), logp], axis=1))
    total = 0.0
    for path in price:
        x = liq / np.sqrt(path)
        y = liq * np.sqrt(path)
        total += lvr.realised_lvr(x, y, path)
    sim = total / paths
    closed = lvr.expected_lvr_constant_product(liq, p0, sigma, horizon)
    assert sim == pytest.approx(closed, rel=0.04)


def test_pnl_decomposition_identity() -> None:
    rng = np.random.default_rng(3)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200)))
    p = np.concatenate([[100.0], p])
    x = 50.0 / np.sqrt(p / 100.0)
    y = 50.0 * 100.0 * np.sqrt(p / 100.0)
    res = lvr.lp_pnl_decomposition(x, y, p, fees=2.5)
    assert res.total == pytest.approx(res.hold + res.rebalancing - res.lvr + res.fees)
    assert res.lvr > 0
    assert res.hold == pytest.approx(x[0] * (p[-1] - p[0]))


def test_realised_lvr_validation() -> None:
    with pytest.raises(ValueError):
        lvr.realised_lvr(np.ones(3), np.ones(2), np.ones(3))


def test_sqrt_block_time_scaling() -> None:
    sigma = 0.9
    year = 365 * 24 * 3600
    d12, d48 = 12 / year, 48 / year
    assert lvr.price_move_std(sigma, d48) == pytest.approx(2 * lvr.price_move_std(sigma, d12))
    rng = np.random.default_rng(11)
    r = rng.normal(0, sigma * math.sqrt(d12), 200_000)
    assert lvr.estimate_sigma(r, d12) == pytest.approx(sigma, rel=0.01)
    # summing four blocks of returns gives the same sigma at four times the block time
    r4 = r[: len(r) // 4 * 4].reshape(-1, 4).sum(axis=1)
    assert lvr.estimate_sigma(r4, 4 * d12) == pytest.approx(sigma, rel=0.02)


def test_arbitrage_probability() -> None:
    sigma, dt, fee = 0.8, 12 / (365 * 24 * 3600), 0.003
    p = lvr.arbitrage_probability(sigma, dt, fee)
    band = -math.log(1 - fee)
    s = sigma * math.sqrt(dt)
    assert p == pytest.approx(2 * (1 - norm.cdf(band / s)))
    rng = np.random.default_rng(5)
    mc = float(np.mean(np.abs(rng.normal(0, s, 400_000)) > band))
    assert p == pytest.approx(mc, abs=0.005)
    assert lvr.arbitrage_probability(sigma, 4 * dt, fee) > p
