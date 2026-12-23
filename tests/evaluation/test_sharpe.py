from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from holdingsalpha.evaluation.sharpe import (
    annualize,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)


def _returns(seed: int = 0, n: int = 500, mu: float = 0.001) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_t(6, size=n) * 0.01 + mu


def test_sharpe_and_annualize() -> None:
    r = np.array([0.01, 0.02, -0.01, 0.03])
    assert sharpe_ratio(r) == pytest.approx(r.mean() / r.std(ddof=1))
    assert annualize(0.1, 252) == pytest.approx(0.1 * np.sqrt(252))


def test_psr_hand_computation() -> None:
    r = _returns()
    n = r.size
    m = r - r.mean()
    sr = r.mean() / r.std(ddof=1)
    skew = (m**3).mean() / (m**2).mean() ** 1.5
    kurt = (m**4).mean() / (m**2).mean() ** 2
    z = (sr - 0.02) * np.sqrt(n - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    assert probabilistic_sharpe_ratio(r, 0.02) == pytest.approx(float(stats.norm.cdf(z)), rel=1e-10)


def test_psr_normal_case_reduces_to_simple_formula() -> None:
    rng = np.random.default_rng(4)
    r = rng.normal(0.002, 0.01, size=100_000)
    sr = sharpe_ratio(r)
    z = sr * np.sqrt(r.size - 1) / np.sqrt(1 + sr**2 / 2)
    assert probabilistic_sharpe_ratio(r, 0.0) == pytest.approx(float(stats.norm.cdf(z)), abs=1e-3)


def test_expected_max_sharpe_values() -> None:
    assert expected_max_sharpe(1, 0.5) == 0.0
    g = 0.5772156649015329
    expected = np.sqrt(0.04) * ((1 - g) * stats.norm.ppf(1 - 1 / 100) + g * stats.norm.ppf(1 - 1 / (100 * np.e)))
    assert expected_max_sharpe(100, 0.04) == pytest.approx(float(expected))
    assert expected_max_sharpe(1000, 0.04) > expected_max_sharpe(100, 0.04) > expected_max_sharpe(10, 0.04)


def test_dsr_falls_with_trials() -> None:
    r = _returns(mu=0.002)
    values = [deflated_sharpe_ratio(r, n, 0.0004) for n in (1, 5, 50, 500, 5000)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    assert values[0] == pytest.approx(probabilistic_sharpe_ratio(r, 0.0))


def test_min_track_record_length_consistent_with_psr() -> None:
    r = _returns(mu=0.002)
    need = min_track_record_length(r, 0.0, 0.95)
    assert need > 1
    # PSR at the sample length equals the confidence level when n equals the requirement
    sr = sharpe_ratio(r)
    m = r - r.mean()
    skew = (m**3).mean() / (m**2).mean() ** 1.5
    kurt = (m**4).mean() / (m**2).mean() ** 2
    z = sr * np.sqrt(need - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    assert float(stats.norm.cdf(z)) == pytest.approx(0.95)
    assert min_track_record_length(-r) == float("inf")
