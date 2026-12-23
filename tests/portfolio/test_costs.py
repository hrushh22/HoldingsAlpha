from __future__ import annotations

import numpy as np

from holdingsalpha.portfolio.costs import abdi_ranaldo, corwin_schultz, net_returns, trade_cost


def test_corwin_schultz_exact_when_range_is_all_spread() -> None:
    s = 0.01
    h = 100.0 * (1 + s / 2) * np.ones(10)
    lo = 100.0 * (1 - s / 2) * np.ones(10)
    est = corwin_schultz(h, lo)
    assert np.allclose(est, s, atol=1e-12)


def test_abdi_ranaldo_recovers_spread() -> None:
    rng = np.random.default_rng(0)
    n, s = 20000, 0.01
    mid = np.cumsum(rng.normal(scale=0.001, size=n))
    sign = rng.choice([-1.0, 1.0], size=n)
    close = np.exp(mid + sign * s / 2)
    high = np.exp(mid + 0.01)
    low = np.exp(mid - 0.01)
    est = abdi_ranaldo(high, low, close, window=n - 1)
    assert abs(est[-1] - s) / s < 0.1


def test_trade_cost_formula() -> None:
    c = trade_cost(np.array([-1e6]), 0.002, 0.02, 1e8, eta=0.5)
    expected = 0.001 * 1e6 + 0.5 * 0.02 * np.sqrt(1e6 / 1e8) * 1e6
    assert np.isclose(c[0], expected)


def test_net_returns_accounting() -> None:
    w = np.array([[0.5, -0.5], [0.5, -0.5], [0.0, 0.0]])
    r = np.full((3, 2), 0.01)
    out = net_returns(w, r, spread=0.0, sigma=0.0, adv=1e9, capital=1e6)
    assert np.allclose(out.turnover, [1.0, 0.0, 1.0])
    assert np.allclose(out.net, out.gross)
    out2 = net_returns(w, r, spread=0.002, sigma=0.0, adv=1e9, capital=1e6)
    assert np.allclose(out2.cost, [0.001, 0.0, 0.001])
    assert np.allclose(out2.gross - out2.cost, out2.net)
