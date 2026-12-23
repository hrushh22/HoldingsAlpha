from __future__ import annotations

import numpy as np

from holdingsalpha.portfolio.optimizer import hrp_weights, mean_variance, min_variance, signal_weighted


def _problem(n: int = 8, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return rng.normal(scale=0.02, size=n), a @ a.T / n * 0.01 + np.eye(n) * 0.001


def test_unconstrained_matches_closed_form() -> None:
    mu, sigma = _problem()
    w = mean_variance(mu, sigma, gamma=2.0, dollar_neutral=False)
    assert np.allclose(w, np.linalg.solve(sigma, mu) / 4.0, atol=1e-5)


def test_constraints_hold() -> None:
    mu, sigma = _problem(10)
    beta = np.linspace(0.5, 1.5, 10)
    sectors = np.zeros((10, 2))
    sectors[:5, 0] = 1
    sectors[5:, 1] = 1
    w = mean_variance(mu, sigma, 2.0, beta=beta, sector_matrix=sectors, cap=0.3, gross_max=1.0)
    assert abs(w.sum()) < 1e-6
    assert abs(beta @ w) < 1e-6
    assert np.allclose(sectors.T @ w, 0, atol=1e-6)
    assert np.abs(w).max() <= 0.3 + 1e-6
    assert np.abs(w).sum() <= 1.0 + 1e-6


def test_transaction_cost_shrinks_trades() -> None:
    mu, sigma = _problem()
    prev = np.zeros(8)
    free = mean_variance(mu, sigma, 2.0, w_prev=prev, cost=0.0)
    costly = mean_variance(mu, sigma, 2.0, w_prev=prev, cost=0.5)
    assert np.abs(costly).sum() < np.abs(free).sum()


def test_min_variance_matches_closed_form_when_long_only_inactive() -> None:
    sigma = np.diag([0.04, 0.01, 0.02])
    w = min_variance(sigma, long_only=True)
    ref = (1 / np.diag(sigma)) / np.sum(1 / np.diag(sigma))
    assert np.allclose(w, ref, atol=1e-5)


def test_signal_weighted() -> None:
    w = signal_weighted(np.array([3.0, 1.0, -1.0, -3.0]), gross=2.0)
    assert np.isclose(np.abs(w).sum(), 2.0)
    assert abs(w.sum()) < 1e-12


def test_hrp_diagonal_is_inverse_variance_like_and_blocks() -> None:
    w = hrp_weights(np.diag([1.0, 1.0]))
    assert np.allclose(w, [0.5, 0.5])
    var = np.array([1.0, 4.0, 9.0, 16.0])
    w = hrp_weights(np.diag(var))
    assert np.isclose(w.sum(), 1.0)
    assert np.all(np.diff(w[np.argsort(var)]) < 0)
    assert w[0] > w[3]
