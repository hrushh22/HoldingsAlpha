"""Portfolio construction: constrained mean-variance, minimum variance, signal weights and HRP."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

Array = NDArray[np.float64]


def _risk_expr(sigma: Array, w: cp.Variable) -> cp.Expression:
    vals, vecs = np.linalg.eigh((sigma + sigma.T) / 2.0)
    root = np.sqrt(np.maximum(vals, 0.0))[:, None] * vecs.T
    return cp.sum_squares(root @ w)


def _constraints(
    w: cp.Variable,
    dollar_neutral: bool,
    beta: Array | None,
    sector_matrix: Array | None,
    cap: float | None,
    gross_max: float | None,
    long_only: bool,
) -> list[cp.Constraint]:
    cons: list[cp.Constraint] = []
    if dollar_neutral:
        cons.append(cp.sum(w) == 0)
    if beta is not None:
        cons.append(beta @ w == 0)
    if sector_matrix is not None:
        cons.append(sector_matrix.T @ w == 0)
    if cap is not None:
        cons.append(w <= cap)
        if not long_only:
            cons.append(w >= -cap)
    if long_only:
        cons.append(w >= 0)
    if gross_max is not None:
        cons.append(cp.norm1(w) <= gross_max)
    return cons


def _solve(problem: cp.Problem) -> None:
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise ValueError(f"optimisation failed with status {problem.status}")


def mean_variance(
    mu: Array,
    sigma: Array,
    gamma: float,
    w_prev: Array | None = None,
    cost: float | Array = 0.0,
    dollar_neutral: bool = True,
    beta: Array | None = None,
    sector_matrix: Array | None = None,
    cap: float | None = None,
    gross_max: float | None = None,
    long_only: bool = False,
) -> Array:
    """Maximise w'mu - gamma w'Sigma w - cost'|w - w_prev| under linear and box constraints."""
    n = mu.shape[0]
    w = cp.Variable(n)
    obj = mu @ w - gamma * _risk_expr(sigma, w)
    if w_prev is not None:
        c = np.broadcast_to(np.asarray(cost, dtype=np.float64), (n,))
        obj = obj - cp.sum(cp.multiply(c, cp.abs(w - w_prev)))
    cons = _constraints(w, dollar_neutral, beta, sector_matrix, cap, gross_max, long_only)
    _solve(cp.Problem(cp.Maximize(obj), cons))
    return np.asarray(w.value, dtype=np.float64)


def min_variance(
    sigma: Array,
    long_only: bool = True,
    cap: float | None = None,
    beta: Array | None = None,
    sector_matrix: Array | None = None,
) -> Array:
    """Fully invested minimum variance portfolio."""
    n = sigma.shape[0]
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, *_constraints(w, False, beta, sector_matrix, cap, None, long_only)]
    _solve(cp.Problem(cp.Minimize(_risk_expr(sigma, w)), cons))
    return np.asarray(w.value, dtype=np.float64)


def signal_weighted(signal: Array, gross: float = 1.0, dollar_neutral: bool = True) -> Array:
    """Weights proportional to the signal, demeaned if dollar neutral, scaled to the gross leverage."""
    s = signal - signal.mean() if dollar_neutral else signal.copy()
    total = np.abs(s).sum()
    if total == 0.0:
        return np.zeros_like(s)
    return np.asarray(s * gross / total, dtype=np.float64)


def _cluster_var(cov: Array, idx: list[int]) -> float:
    sub = cov[np.ix_(idx, idx)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def hrp_weights(cov: Array) -> Array:
    """Hierarchical risk parity of Lopez de Prado (2016) with single linkage."""
    n = cov.shape[0]
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    dist = np.sqrt((1.0 - corr) / 2.0)
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    order = [int(i) for i in leaves_list(link)]

    w = np.ones(n)
    clusters: list[list[int]] = [order]
    while clusters:
        clusters = [c for c in clusters if len(c) > 1]
        nxt: list[list[int]] = []
        for c in clusters:
            half = len(c) // 2
            left, right = c[:half], c[half:]
            v_l, v_r = _cluster_var(cov, left), _cluster_var(cov, right)
            alpha = 1.0 - v_l / (v_l + v_r)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
            nxt.extend([left, right])
        clusters = nxt
    return np.asarray(w / w.sum(), dtype=np.float64)
