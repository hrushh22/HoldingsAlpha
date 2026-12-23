from __future__ import annotations

import numpy as np

from holdingsalpha.crypto.micro.leadlag import hayashi_yoshida, lead_lag


def test_hy_equals_realized_covariance_on_common_grid() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 101.0)
    x = np.cumsum(rng.normal(size=101))
    y = 0.5 * x + np.cumsum(rng.normal(size=101))
    assert np.isclose(hayashi_yoshida(t, x, t, y), np.sum(np.diff(x) * np.diff(y)))


def test_hy_hand_example_async() -> None:
    tx = np.array([0.0, 2.0, 4.0])
    ty = np.array([1.0, 3.0, 5.0])
    x = np.array([0.0, 1.0, 3.0])
    y = np.array([0.0, 2.0, 7.0])
    # x intervals (0,2],(2,4]; y intervals (1,3],(3,5]; overlaps: (x1,y1) and (x2,y1) and (x2,y2)
    expected = 1 * 2 + 2 * 2 + 2 * 5
    assert np.isclose(hayashi_yoshida(tx, x, ty, y), expected)


def test_lead_lag_recovers_known_delay() -> None:
    rng = np.random.default_rng(1)
    dt, n, delay_steps = 0.01, 40_000, 50
    path = np.cumsum(rng.normal(size=n))
    grid = np.asarray(np.arange(n) * dt, dtype=np.float64)
    ia = np.sort(rng.choice(n, 2500, replace=False))
    ib = np.sort(rng.choice(np.arange(delay_steps, n), 2500, replace=False))
    t_a, a_ = grid[ia], path[ia]
    t_b, b_ = grid[ib], path[ib - delay_steps]  # b copies a with delay of 0.5
    lags = np.asarray(np.arange(-1.0, 1.0001, 0.1), dtype=np.float64)
    res = lead_lag(t_a, a_, t_b, b_, lags)
    assert np.isclose(res.best_lag, 0.5)
    assert res.ratio > 5.0
    swapped = lead_lag(t_b, b_, t_a, a_, lags)
    assert np.isclose(swapped.best_lag, -0.5)
    assert swapped.ratio < 0.2
