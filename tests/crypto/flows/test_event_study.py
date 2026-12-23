from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from holdingsalpha.crypto.flows import event_study as es


def test_select_event_days_thins_neighbours() -> None:
    flow = np.random.default_rng(0).normal(0, 0.1, 50)
    flow[10], flow[12], flow[30] = 5.0, 9.0, -7.0
    assert es.select_event_days(flow, quantile=0.94, min_gap=5) == [12, 30]


def test_injected_effect_is_detected_and_matches_scipy() -> None:
    rng = np.random.default_rng(42)
    n = 1500
    r = rng.normal(0.0005, 0.01, n)
    events = list(range(100, 1400, 40))
    for e in events:
        r[e + 1] += 0.03  # abnormal return the day after
    res = es.event_study(r, events, pre=5, post=10, estimation=60)
    d1 = int(np.flatnonzero(res.rel_days == 1)[0])
    assert res.mean_ar[d1] == pytest.approx(0.03, abs=0.01)
    assert res.car_p[int(np.flatnonzero(res.rel_days == 1)[0])] < 0.001
    car = np.cumsum(res.abnormal, axis=1)
    ref = stats.ttest_1samp(car[:, -1], 0.0)
    assert res.car_t[-1] == pytest.approx(ref.statistic)
    assert res.mean_car[-1] == pytest.approx(car[:, -1].mean())
    assert res.to_frame().height == 16


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_expected_return_uses_pre_window_mean() -> None:
    r = np.arange(100, dtype=np.float64)
    res = es.event_study(r, [80, 90], pre=2, post=2, estimation=10, gap=1)
    # event 80: window days 78..82, estimation days 67..76 with mean 71.5
    assert res.abnormal[0, 0] == pytest.approx(78 - 71.5)


def test_no_effect_not_rejected_and_edges_dropped() -> None:
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 800)
    res = es.event_study(r, [3, 100, 200, 300, 400, 500, 600, 799], 5, 10, 60)
    assert res.event_index == [100, 200, 300, 400, 500, 600]
    assert res.car_p.min() > 0.001
    with pytest.raises(ValueError):
        es.event_study(r, [3, 4])


def test_reversal_detected() -> None:
    rng = np.random.default_rng(8)
    r = rng.normal(0, 0.005, 1500)
    events = list(range(100, 1400, 50))
    for e in events:
        r[e] += 0.04
        r[e + 3] -= 0.04
    res = es.event_study(r, events, pre=2, post=8)
    change, p = es.reversal_test(res, peak_day=0, end_day=5)
    assert change < -0.02 and p < 0.001
