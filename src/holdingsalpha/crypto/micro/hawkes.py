"""Hawkes processes with exponential kernels: simulation, likelihood, fitting and goodness of fit.

The intensity of component i is
    lambda_i(t) = mu_i + sum_j alpha_ij * beta_ij * sum_{t_k^j < t} exp(-beta_ij * (t - t_k^j)),
so alpha_ij is the expected number of type i events triggered by one type j event
and beta_ij is the decay rate. The branching matrix is alpha.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, stats

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


@dataclass(frozen=True)
class HawkesParams:
    """Baseline rates mu (d), branching matrix alpha (d x d) and decay rates beta (d x d)."""

    mu: F64
    alpha: F64
    beta: F64

    @property
    def dim(self) -> int:
        return len(self.mu)


def univariate(mu: float, alpha: float, beta: float) -> HawkesParams:
    """Build one dimensional parameters."""
    return HawkesParams(np.array([mu]), np.array([[alpha]]), np.array([[beta]]))


def branching_ratio(alpha: F64) -> float:
    """Spectral radius of the branching matrix. Below one the process is stationary."""
    return float(np.max(np.abs(np.linalg.eigvals(alpha))))


def simulate(params: HawkesParams, horizon: float, rng: np.random.Generator) -> tuple[F64, I64]:
    """Simulate by Ogata thinning. Returns event times and component labels on [0, horizon]."""
    d = params.dim
    state = np.zeros((d, d))  # state[i, j] = sum_k exp(-beta_ij (t - t_k^j))
    t = 0.0
    times: list[float] = []
    marks: list[int] = []

    def intensity() -> F64:
        return np.asarray(params.mu + (params.alpha * params.beta * state).sum(axis=1), dtype=np.float64)

    while True:
        bound = float(intensity().sum())  # intensities only decay until the next event
        w = rng.exponential(1.0 / bound)
        t_new = t + w
        if t_new > horizon:
            break
        state = state * np.exp(-params.beta * w)
        t = t_new
        lam = intensity()
        u = rng.uniform(0.0, bound)
        if u <= lam.sum():
            i = int(np.searchsorted(np.cumsum(lam), u, side="right"))
            i = min(i, d - 1)
            times.append(t)
            marks.append(i)
            state[:, i] += 1.0
    return np.array(times, dtype=np.float64), np.array(marks, dtype=np.int64)


def _scan(params: HawkesParams, times: F64, marks: I64, horizon: float) -> tuple[F64, F64, F64]:
    """Return intensity and compensator at each event (own component) and the compensator at the horizon."""
    d = params.dim
    n = len(times)
    state = np.zeros((d, d))
    counts = np.zeros(d)
    lam = np.empty(n)
    comp = np.empty(n)
    prev = 0.0
    for k in range(n):
        t = times[k]
        i = int(marks[k])
        state *= np.exp(-params.beta * (t - prev))
        prev = t
        lam[k] = params.mu[i] + float(np.sum(params.alpha[i] * params.beta[i] * state[i]))
        comp[k] = params.mu[i] * t + float(np.sum(params.alpha[i] * (counts - state[i])))
        state[:, i] += 1.0
        counts[i] += 1.0
    state *= np.exp(-params.beta * (horizon - prev))
    comp_end = params.mu * horizon + (params.alpha * (counts[None, :] - state)).sum(axis=1)
    return lam, comp, np.asarray(comp_end, dtype=np.float64)


def log_likelihood(params: HawkesParams, times: F64, marks: I64, horizon: float) -> float:
    """Exact log-likelihood using the recursive form of the exponential kernel sums."""
    lam, _, comp_end = _scan(params, times, marks, horizon)
    if np.any(lam <= 0):
        return -np.inf
    return float(np.sum(np.log(lam)) - np.sum(comp_end))


def _unpack(x: F64, d: int, fixed_beta: F64 | None) -> HawkesParams:
    mu = x[:d]
    alpha = x[d : d + d * d].reshape(d, d)
    beta = fixed_beta if fixed_beta is not None else x[d + d * d :].reshape(d, d)
    return HawkesParams(mu, alpha, beta)


def fit(
    times: F64,
    marks: I64,
    horizon: float,
    dim: int,
    *,
    beta_init: float = 1.0,
    fixed_beta: F64 | None = None,
    max_radius: float = 0.99,
) -> HawkesParams:
    """Maximum likelihood fit with the constraint that the spectral radius of alpha stays below max_radius."""
    d = dim
    rate = np.bincount(marks, minlength=d) / horizon
    x0 = np.concatenate([0.5 * rate, np.full(d * d, 0.3 / d)])
    lower = [1e-8] * d + [0.0] * (d * d)
    upper = [np.inf] * d + [max_radius] * (d * d)
    if fixed_beta is None:
        x0 = np.concatenate([x0, np.full(d * d, beta_init)])
        lower += [1e-3] * (d * d)
        upper += [1e3] * (d * d)

    def objective(x: F64) -> float:
        ll = log_likelihood(_unpack(x, d, fixed_beta), times, marks, horizon)
        return -ll / len(times) if np.isfinite(ll) else 1e10

    def stationarity(x: F64) -> float:
        return max_radius - branching_ratio(x[d : d + d * d].reshape(d, d))

    res = optimize.minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=optimize.Bounds(lower, upper),
        constraints=[{"type": "ineq", "fun": stationarity}],
        options={"maxiter": 300, "ftol": 1e-10},
    )
    return _unpack(np.asarray(res.x, dtype=np.float64), d, fixed_beta)


def time_rescaled_residuals(params: HawkesParams, times: F64, marks: I64, horizon: float) -> list[F64]:
    """Compensator increments between consecutive events of each component. They are Exp(1) under the model."""
    _, comp, _ = _scan(params, times, marks, horizon)
    out: list[F64] = []
    for i in range(params.dim):
        c = comp[marks == i]
        out.append(np.diff(np.concatenate([[0.0], c])))
    return out


def ks_goodness_of_fit(residuals: F64) -> tuple[float, float]:
    """Kolmogorov-Smirnov statistic and p-value of the residuals against the unit exponential."""
    res = stats.kstest(residuals, "expon")
    return float(res.statistic), float(res.pvalue)
