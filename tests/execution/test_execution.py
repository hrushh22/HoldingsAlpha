from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from holdingsalpha.execution import (
    almgren_chriss_schedule,
    implementation_shortfall,
    run_backtest,
    simulate_execution,
    twap_schedule,
    vwap_schedule,
)


def test_schedules_sum_to_total() -> None:
    assert twap_schedule(100, 5).sum() == pytest.approx(100)
    assert vwap_schedule(100, np.array([1.0, 3.0, 1.0])).tolist() == pytest.approx([20, 60, 20])
    for k in (0.0, 0.5, 3.0):
        assert almgren_chriss_schedule(100, 10, k).sum() == pytest.approx(100)


def test_ac_front_loads_and_reduces_to_twap() -> None:
    assert almgren_chriss_schedule(100, 10, 0.0).tolist() == pytest.approx(twap_schedule(100, 10).tolist())
    ac = almgren_chriss_schedule(100, 10, 2.0)
    assert ac[0] > ac[-1] and np.all(np.diff(ac) <= 1e-12)


def test_shortfall_positive_for_buys_with_impact() -> None:
    s = twap_schedule(100, 10)
    fills = simulate_execution(s, np.full(10, 50.0), 0.001, 0.0005)
    assert implementation_shortfall(s, fills, 50.0) > 0
    sell = simulate_execution(s, np.full(10, 50.0), 0.001, 0.0005, side=-1)
    assert implementation_shortfall(s, sell, 50.0, side=-1) > 0


def test_ac_beats_twap_when_drift_hurts() -> None:
    s_t, s_a = twap_schedule(1000, 10), almgren_chriss_schedule(1000, 10, 2.0)
    prices = 50.0 + 0.02 * np.arange(10)
    cost = [implementation_shortfall(s, simulate_execution(s, prices, 0.0, 0.0), 50.0) for s in (s_t, s_a)]
    assert cost[1] < cost[0]


def _rets() -> pl.DataFrame:
    d0 = date(2024, 1, 1)
    rows = [(d0 + timedelta(days=i), s, r) for i in range(6) for s, r in (("A", 0.01), ("B", -0.01))]
    return pl.DataFrame(rows, schema=["date", "security", "ret"], orient="row")


def test_backtest_latency_and_costs() -> None:
    d0 = date(2024, 1, 1)
    w = pl.DataFrame(
        [(d0 + timedelta(days=i), s, x) for i in range(5) for s, x in (("A", 0.5), ("B", -0.5))],
        schema=["date", "security", "weight"],
        orient="row",
    )
    res = run_backtest(w, _rets(), cost_bps=10.0, latency_days=1)
    assert res.daily["date"].min() == d0 + timedelta(days=1)
    assert res.gross_return == pytest.approx(5 * 0.01)
    assert res.net_return == pytest.approx(5 * 0.01 - 1.0 * 10 / 1e4)
    with pytest.raises(ValueError):
        run_backtest(w, _rets(), latency_days=0)
