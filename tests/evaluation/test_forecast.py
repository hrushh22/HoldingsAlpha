from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from holdingsalpha.evaluation.forecast import diebold_mariano


def test_hand_example_h1_mse() -> None:
    e1 = np.array([1.0, -1.0, 2.0, 0.5, -0.5, 1.5])
    e2 = np.array([0.5, 1.5, -1.0, 1.0, 0.5, -0.5])
    d = e1**2 - e2**2
    n = d.size
    var = ((d - d.mean()) ** 2).sum() / n / n
    expected = d.mean() / np.sqrt(var) * np.sqrt((n + 1 - 2 + 0) / n)
    res = diebold_mariano(e1, e2, h=1)
    assert res.statistic == pytest.approx(float(expected))
    assert res.pvalue == pytest.approx(float(2 * stats.t.sf(abs(expected), n - 1)))


def test_hand_example_h2_includes_first_autocovariance() -> None:
    rng = np.random.default_rng(0)
    e1 = rng.normal(size=40)
    e2 = rng.normal(size=40)
    d = np.abs(e1) - np.abs(e2)
    n = d.size
    c = d - d.mean()
    var = (c @ c / n + 2 * (c[1:] @ c[:-1]) / n) / n
    expected = d.mean() / np.sqrt(var) * np.sqrt((n + 1 - 4 + 2 / n) / n)
    assert diebold_mariano(e1, e2, h=2, loss="mae").statistic == pytest.approx(float(expected))


def test_symmetry() -> None:
    rng = np.random.default_rng(1)
    e1 = rng.normal(size=100)
    e2 = rng.normal(scale=1.3, size=100)
    a = diebold_mariano(e1, e2, h=3)
    b = diebold_mariano(e2, e1, h=3)
    assert a.statistic == pytest.approx(-b.statistic)
    assert a.pvalue == pytest.approx(b.pvalue)


def test_detects_better_forecast_and_not_equal_ones() -> None:
    rng = np.random.default_rng(2)
    good = rng.normal(scale=1.0, size=500)
    bad = rng.normal(scale=1.5, size=500)
    res = diebold_mariano(good, bad)
    assert res.statistic < -3
    assert res.pvalue < 0.01
    same = diebold_mariano(good, rng.normal(scale=1.0, size=500))
    assert same.pvalue > 0.01


def test_invalid_loss() -> None:
    with pytest.raises(ValueError):
        diebold_mariano(np.ones(5), np.ones(5), loss="huber")
