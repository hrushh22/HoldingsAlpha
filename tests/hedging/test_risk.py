import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from holdingsalpha.hedging.risk import expected_shortfall, paired_bootstrap, ru_cvar


def test_normal_expected_shortfall() -> None:
    pnl = np.random.default_rng(0).standard_normal(2_000_000)
    exact = norm.pdf(norm.ppf(0.95)) / 0.05
    assert expected_shortfall(pnl, 0.95) == pytest.approx(exact, abs=0.01)


def test_ru_minimum_is_cvar() -> None:
    pnl = np.random.default_rng(1).standard_normal(200_000)
    r = minimize_scalar(lambda w: ru_cvar(pnl, w, 0.95), bounds=(0.0, 4.0), method="bounded")
    assert r.x == pytest.approx(norm.ppf(0.95), abs=0.03)
    assert r.fun == pytest.approx(expected_shortfall(pnl, 0.95), abs=1e-3)


def test_uniform_es() -> None:
    pnl = -np.arange(1, 101, dtype=float)
    assert expected_shortfall(pnl, 0.95) == pytest.approx(98.0)


def test_bootstrap_interval_covers_mean() -> None:
    x = np.random.default_rng(2).standard_normal(5000)
    point, lo, hi = paired_bootstrap(lambda i: np.array([x[i].mean()]), x.size, 300)
    assert lo[0] < point[0] < hi[0] and lo[0] < 0.0 < hi[0]
