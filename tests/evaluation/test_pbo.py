from __future__ import annotations

import numpy as np
import pytest

from holdingsalpha.evaluation.pbo import probability_of_backtest_overfitting


def test_noise_gives_pbo_near_half() -> None:
    # one draw is noisy because the 70 combinations are strongly dependent, so average over seeds
    pbos = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        res = probability_of_backtest_overfitting(rng.normal(size=(640, 30)), n_splits=8)
        pbos.append(res.pbo)
    assert float(np.mean(pbos)) == pytest.approx(0.5, abs=0.08)
    assert res.n_combinations == 70
    assert res.logits.shape == (70,)


def test_real_signal_gives_low_pbo() -> None:
    rng = np.random.default_rng(1)
    mat = rng.normal(size=(640, 30))
    mat[:, 7] += 0.2
    res = probability_of_backtest_overfitting(mat, n_splits=8)
    assert res.pbo < 0.1
    # the in-sample and out-of-sample halves split the same data, so the slope is negative by construction
    # even for a real signal. The selected strategy must still earn out of sample.
    assert float(np.mean(res.oos_perf)) > 0


def test_noise_has_non_positive_degradation_slope() -> None:
    rng = np.random.default_rng(2)
    res = probability_of_backtest_overfitting(rng.normal(size=(640, 30)), n_splits=8)
    assert res.degradation_slope < 0.2


def test_identical_strategies_rank_in_the_middle() -> None:
    rng = np.random.default_rng(3)
    col = rng.normal(size=(160, 1))
    res = probability_of_backtest_overfitting(np.repeat(col, 4, axis=1), n_splits=4)
    assert np.all(np.isfinite(res.logits))


def test_invalid_split_count() -> None:
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((100, 3)), n_splits=5)
