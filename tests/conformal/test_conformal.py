from __future__ import annotations

import math

import numpy as np

from holdingsalpha.conformal.aci import aci_intervals, aci_update, rolling_aci_intervals
from holdingsalpha.conformal.coverage import coverage_by_period, rolling_coverage
from holdingsalpha.conformal.risk_control import OnlineCRC, crc_var_threshold, exceedance_loss
from holdingsalpha.conformal.split import abs_residual_interval, conformal_quantile, cqr_interval
from holdingsalpha.conformal.weighted import (
    recency_weights,
    regime_weights,
    weighted_interval,
    weighted_quantile,
)


def test_split_coverage_exchangeable() -> None:
    rng = np.random.default_rng(0)
    cal = rng.normal(size=1000)
    test = rng.normal(size=20000)
    lo, hi = abs_residual_interval(np.zeros(20000), cal, np.zeros(1000), 0.1)
    cov = np.mean((test >= lo) & (test <= hi))
    # coverage over a fixed calibration set has a standard deviation near 0.0095, so allow about 3 sigma
    assert abs(cov - 0.9) < 0.03


def test_cqr_coverage_heteroskedastic() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0.5, 2.0, 30000)
    y = rng.normal(scale=x)
    lo, hi = -1.0 * x, 1.0 * x  # deliberately miscalibrated bands
    lo_t, hi_t = cqr_interval(lo[20000:], hi[20000:], y[:20000], lo[:20000], hi[:20000], 0.1)
    cov = np.mean((y[20000:] >= lo_t) & (y[20000:] <= hi_t))
    assert abs(cov - 0.9) < 0.015


def test_conformal_quantile_small_sample() -> None:
    s = np.arange(1.0, 10.0)
    assert conformal_quantile(s, 0.2) == 8.0
    assert math.isinf(conformal_quantile(s, 0.05))


def _shift_series() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    sd = np.r_[np.ones(500), np.full(2500, 3.0)]
    return np.asarray(rng.normal(scale=sd), dtype=np.float64), np.abs(rng.normal(size=400))


def test_aci_recovers_coverage_after_variance_shift() -> None:
    y, calib = _shift_series()
    pred = np.zeros_like(y)
    q = conformal_quantile(calib, 0.1)
    split_cov = np.mean(np.abs(y[500:]) <= q)
    assert split_cov < 0.6
    lo, hi, _ = aci_intervals(y, pred, calib, 0.1, gamma=0.01)
    aci_cov = np.mean((y[500:] >= lo[500:]) & (y[500:] <= hi[500:]))
    assert abs(aci_cov - 0.9) < 0.03
    lo_r, hi_r, _ = rolling_aci_intervals(y, pred, calib, 0.1, gamma=0.01, window=200)
    assert abs(np.mean((y[500:] >= lo_r[500:]) & (y[500:] <= hi_r[500:])) - 0.9) < 0.03


def test_aci_update_direction() -> None:
    assert aci_update(0.1, True, 0.1, 0.05) < 0.1
    assert aci_update(0.1, False, 0.1, 0.05) > 0.1


def test_weighted_quantile_equal_weights_matches_conformal() -> None:
    rng = np.random.default_rng(3)
    for n in (9, 20, 99, 250):
        s = rng.normal(size=n)
        for alpha in (0.05, 0.1, 0.2, 0.5):
            assert weighted_quantile(s, np.ones(n), alpha) == conformal_quantile(s, alpha)


def test_recency_and_regime_weights_shift_the_quantile() -> None:
    n = 400
    scores = np.r_[np.full(200, 5.0), np.full(200, 1.0)] + np.random.default_rng(0).uniform(0, 0.1, n)
    ages = np.arange(n, 0, -1, dtype=float)
    assert weighted_quantile(scores, recency_weights(ages, 30.0), 0.1) < 2.0
    assert weighted_quantile(scores, np.ones(n), 0.1) > 4.0
    reg = np.r_[np.full(200, 1.0), np.full(200, 0.0)]
    assert np.allclose(regime_weights(reg, 0.0, 0.5)[:200], np.exp(-2.0))
    lo, hi = weighted_interval(0.0, scores, ages, reg, 1.0, 0.1, halflife=1e9, bandwidth=0.3)
    assert hi > 4.0 and lo == -hi


def test_crc_controls_expected_exceedance() -> None:
    rng = np.random.default_rng(5)
    target, bound, n = 0.0005, 0.2, 300
    risks = []
    for _ in range(300):
        lam = crc_var_threshold(rng.standard_t(4, n) * 0.01, target, bound)
        test = rng.standard_t(4, 4000) * 0.01
        risks.append(exceedance_loss(test, lam, bound).mean())
    assert np.mean(risks) <= target * 1.1


def test_online_crc_tracks_target() -> None:
    rng = np.random.default_rng(6)
    crc = OnlineCRC(target=0.0005, bound=0.2, eta=0.05)
    losses = [crc.update(float(r)) for r in rng.standard_t(4, 20000) * 0.01]
    assert abs(np.mean(losses[2000:]) - 0.0005) < 0.0003


def test_coverage_diagnostics() -> None:
    y = np.array([0.0, 2.0, 0.0, 0.0])
    lo, hi = np.full(4, -1.0), np.full(4, 1.0)
    stats = coverage_by_period(y, lo, hi, np.array([2020, 2020, 2021, 2021]))
    assert stats[2020].coverage == 0.5 and stats[2021].coverage == 1.0
    assert stats[2020].avg_width == 2.0 and stats[2021].n == 2
    rc = rolling_coverage(y, lo, hi, 2)
    assert np.isnan(rc[0]) and np.allclose(rc[1:], [0.5, 0.5, 1.0])
