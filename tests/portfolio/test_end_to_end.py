from __future__ import annotations

import numpy as np

from holdingsalpha.portfolio.end_to_end import BoxMeanVarianceLayer, EqualityMeanVarianceLayer, LayerParams
from holdingsalpha.portfolio.optimizer import mean_variance


def _problem(n: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    a = rng.normal(size=(n, n))
    return rng.normal(scale=0.05, size=n), a @ a.T / n + 0.5 * np.eye(n), rng.normal(size=n)


def _fd(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:  # type: ignore[no-untyped-def]
    g = np.zeros_like(x)
    for i in range(x.size):
        d = np.zeros_like(x)
        d[i] = eps
        g[i] = (f(x + d) - f(x - d)) / (2 * eps)
    return g


def test_equality_layer_matches_cvxpy_and_fd() -> None:
    mu, sigma, c = _problem()
    a = np.vstack([np.ones(6), np.linspace(0.5, 1.5, 6)])
    params = LayerParams(gamma=1.5, a=a, b=np.zeros(2))
    layer = EqualityMeanVarianceLayer()
    w = layer.forward(mu, sigma, params)
    ref = mean_variance(mu, sigma, 1.5, beta=a[1])
    assert np.allclose(w, ref, atol=1e-5)
    dmu = layer.backward(c)
    num = _fd(lambda m: float(c @ EqualityMeanVarianceLayer().forward(m, sigma, params)), mu)
    assert np.allclose(dmu, num, atol=1e-6)


def test_equality_layer_sigma_gradient() -> None:
    mu, sigma, c = _problem(4)
    params = LayerParams(gamma=1.0, a=np.ones((1, 4)), b=np.array([1.0]))
    layer = EqualityMeanVarianceLayer()
    layer.forward(mu, sigma, params)
    _, dsig = layer.backward_all(c)
    num = _fd(lambda s: float(c @ EqualityMeanVarianceLayer().forward(mu, s.reshape(4, 4), params)), sigma.ravel())
    assert np.allclose(dsig.ravel(), num, atol=1e-6)


def test_box_layer_gradient_and_bounds() -> None:
    mu, sigma, c = _problem()
    mu = mu * 4.0
    params = LayerParams(gamma=1.0, lower=-0.05, upper=0.05, n_iter=300)
    layer = BoxMeanVarianceLayer()
    w = layer.forward(mu, sigma, params)
    assert w.min() >= -0.05 and w.max() <= 0.05
    assert np.any(np.isclose(np.abs(w), 0.05))
    ref = mean_variance(mu, sigma, 1.0, dollar_neutral=False, cap=0.05)
    assert np.allclose(w, ref, atol=1e-4)
    dmu = layer.backward(c)
    num = _fd(lambda m: float(c @ BoxMeanVarianceLayer().forward(m, sigma, params)), mu)
    assert np.allclose(dmu, num, atol=1e-6)
