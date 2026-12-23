"""Covariance estimators and an out-of-sample minimum variance comparison."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Estimator = Callable[[Array], Array]


def sample_cov(returns: Array) -> Array:
    """Sample covariance of a T by N return matrix with ddof 1."""
    return np.cov(returns, rowvar=False, ddof=1).reshape(returns.shape[1], returns.shape[1])


def ledoit_wolf_identity(returns: Array) -> tuple[Array, float]:
    """Ledoit-Wolf shrinkage towards a scaled identity. Returns the matrix and the intensity."""
    x = returns - returns.mean(axis=0)
    t, p = x.shape
    s = x.T @ x / t
    mu = np.trace(s) / p
    d2 = float(np.sum((s - mu * np.eye(p)) ** 2))
    # sum over observations of the squared distance between x_k x_k' and S
    b2 = float(np.sum((x**2).sum(axis=1) ** 2) / t - np.sum(s**2)) / t
    b2 = min(b2, d2)
    shrink = 0.0 if d2 == 0.0 else b2 / d2
    return shrink * mu * np.eye(p) + (1.0 - shrink) * s, shrink


def ledoit_wolf_constant_corr(returns: Array) -> tuple[Array, float]:
    """Ledoit-Wolf shrinkage towards the constant correlation target. Returns the matrix and the intensity."""
    x = returns - returns.mean(axis=0)
    t, n = x.shape
    s = x.T @ x / t
    var = np.diag(s).copy()
    sd = np.sqrt(var)
    r_bar = (np.sum(s / np.outer(sd, sd)) - n) / (n * (n - 1))
    target = r_bar * np.outer(sd, sd)
    np.fill_diagonal(target, var)

    y = x**2
    phi_mat = y.T @ y / t - 2.0 * (x.T @ x) * s / t + s**2
    phi = float(phi_mat.sum())

    term1 = (x**3).T @ x / t
    h = x.T @ x / t
    term2 = np.outer(np.diag(h), np.ones(n)) * s
    term3 = h * np.outer(var, np.ones(n))
    term4 = np.outer(var, np.ones(n)) * s
    theta = term1 - term2 - term3 + term4
    np.fill_diagonal(theta, 0.0)
    rho = float(np.trace(phi_mat) + r_bar * np.sum(np.outer(1.0 / sd, sd) * theta))

    gamma = float(np.sum((s - target) ** 2))
    kappa = (phi - rho) / gamma if gamma > 0 else 0.0
    shrink = float(max(0.0, min(1.0, kappa / t)))
    return shrink * target + (1.0 - shrink) * s, shrink


def pca_factor_cov(returns: Array, n_factors: int) -> tuple[Array, Array, Array]:
    """Statistical factor model. Returns covariance, loadings (N by k) and specific variances."""
    s = sample_cov(returns)
    vals, vecs = np.linalg.eigh(s)
    order = np.argsort(vals)[::-1][:n_factors]
    loadings = vecs[:, order] * np.sqrt(np.maximum(vals[order], 0.0))
    common = loadings @ loadings.T
    specific = np.maximum(np.diag(s) - np.diag(common), 1e-12)
    return common + np.diag(specific), loadings, specific


def min_variance_weights(cov: Array) -> Array:
    """Fully invested unconstrained minimum variance weights."""
    ones = np.ones(cov.shape[0])
    x = np.linalg.solve(cov, ones)
    return np.asarray(x / x.sum(), dtype=np.float64)


def default_estimators(n_factors: int = 3) -> dict[str, Estimator]:
    """The estimators compared in the study."""
    return {
        "sample": sample_cov,
        "lw_identity": lambda r: ledoit_wolf_identity(r)[0],
        "lw_constant_corr": lambda r: ledoit_wolf_constant_corr(r)[0],
        "pca_factor": lambda r: pca_factor_cov(r, n_factors)[0],
    }


def oos_min_variance_vol(
    returns: Array,
    estimators: Mapping[str, Estimator],
    window: int,
    step: int = 21,
) -> dict[str, float]:
    """Out-of-sample volatility of the minimum variance portfolio built from each estimator.

    The covariance is refitted every step periods on the trailing window and the
    weights are held for the next step periods. The result is the per-period standard deviation.
    """
    t = returns.shape[0]
    realised: dict[str, list[float]] = {name: [] for name in estimators}
    for start in range(window, t - 1, step):
        fit = returns[start - window : start]
        hold = returns[start : min(start + step, t)]
        for name, est in estimators.items():
            w = min_variance_weights(est(fit))
            realised[name].extend((hold @ w).tolist())
    return {name: float(np.std(vals, ddof=1)) for name, vals in realised.items()}
