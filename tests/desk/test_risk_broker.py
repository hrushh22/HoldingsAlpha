import numpy as np

from holdingsalpha.desk import risk
from holdingsalpha.desk.broker import Broker

LOOSE = risk.Limits(max_weight=0.25, max_gross=10.0, target_vol=10.0)
VOL = np.full(4, 0.001)


def test_name_cap() -> None:
    w, notes = risk.enforce(np.array([0.9, -0.9, 0.1, 0.0]), VOL, 0.0, LOOSE)
    assert np.abs(w).max() <= 0.25 + 1e-12
    assert "name cap applied" in notes


def test_vol_target_scales_down() -> None:
    lim = risk.Limits(max_weight=1.0, max_gross=10.0, target_vol=0.2)
    vol = np.full(4, 0.05)
    w, notes = risk.enforce(np.full(4, 0.5), vol, 0.0, lim)
    pv = np.sqrt(np.sum((w * vol) ** 2)) * np.sqrt(lim.bars_per_year)
    assert abs(pv - 0.2) < 1e-9
    assert any("vol target" in n for n in notes)


def test_gross_cap() -> None:
    lim = risk.Limits(max_weight=1.0, max_gross=1.0, target_vol=100.0)
    w, notes = risk.enforce(np.full(4, 0.5), VOL, 0.0, lim)
    assert abs(np.abs(w).sum() - 1.0) < 1e-9
    assert "gross cap applied" in notes


def test_drawdown_halve_and_flat() -> None:
    base = np.array([0.1, -0.1, 0.1, -0.1])
    w0, _ = risk.enforce(base, VOL, 0.0, LOOSE)
    wh, nh = risk.enforce(base, VOL, 0.15, LOOSE)
    wf, nf = risk.enforce(base, VOL, 0.25, LOOSE)
    assert np.allclose(wh, w0 * 0.5)
    assert "half risk after drawdown" in nh
    assert np.all(wf == 0)
    assert "flat after drawdown breaker" in nf


def test_nan_weights_become_zero() -> None:
    w, _ = risk.enforce(np.array([np.nan, 0.1, 0, 0]), VOL, 0.0, LOOSE)
    assert w[0] == 0


def test_drawdown_fn() -> None:
    assert risk.drawdown([]) == 0.0
    assert abs(risk.drawdown([100.0, 120.0, 90.0]) - 0.25) < 1e-12


def test_costs_positive_and_slices_lower_cost() -> None:
    vol = np.full(3, 1e6)
    target = np.array([0.3, -0.2, 0.1])
    c1 = Broker().rebalance(target, vol, slices=1)
    c4 = Broker().rebalance(target, vol, slices=4)
    assert c1 > 0 and c4 > 0
    assert c4 < c1


def test_trade_cost_positive() -> None:
    b = Broker()
    assert b.trade_cost(np.array([1e5, -1e5]), np.array([1e6, 1e6])) > 0


def test_rebalance_reduces_equity_and_tracks_cost() -> None:
    b = Broker()
    cost = b.rebalance(np.array([0.5, -0.5]), np.array([1e7, 1e7]))
    assert b.equity == 1_000_000.0 - cost
    assert b.cost_paid == cost


def test_funding_sign() -> None:
    long_b = Broker()
    long_b.weights = np.array([0.5])
    short_b = Broker()
    short_b.weights = np.array([-0.5])
    zero = np.array([0.0])
    fund = np.array([0.001])
    assert long_b.step(zero, fund) < 0
    assert short_b.step(zero, fund) > 0
