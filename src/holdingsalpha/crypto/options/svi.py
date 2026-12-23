"""Raw SVI total variance slices with a constrained fit and the Durrleman butterfly check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

Array = NDArray[np.float64]


@dataclass(frozen=True)
class SVIParams:
    """Raw SVI parameters a, b, rho, m and sigma."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def as_array(self) -> Array:
        return np.array([self.a, self.b, self.rho, self.m, self.sigma], dtype=np.float64)

    def min_variance(self) -> float:
        """Smallest total variance on the slice. It must be non negative."""
        return self.a + self.b * self.sigma * float(np.sqrt(1.0 - self.rho**2))


def svi_total_variance(k: ArrayLike, p: SVIParams) -> Array:
    """Total variance w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))."""
    x = np.asarray(k, dtype=np.float64) - p.m
    return np.asarray(p.a + p.b * (p.rho * x + np.sqrt(x * x + p.sigma**2)), dtype=np.float64)


def svi_derivatives(k: ArrayLike, p: SVIParams) -> tuple[Array, Array, Array]:
    """Return w and its first and second derivative in k."""
    x = np.asarray(k, dtype=np.float64) - p.m
    s = np.sqrt(x * x + p.sigma**2)
    return svi_total_variance(k, p), p.b * (p.rho + x / s), p.b * p.sigma**2 / s**3


def durrleman_g(k: ArrayLike, w: ArrayLike, w1: ArrayLike, w2: ArrayLike) -> Array:
    """Durrleman's function g(k). The slice is free of butterfly arbitrage when g >= 0 and w > 0."""
    k_, w_, w1_, w2_ = (np.asarray(a, dtype=np.float64) for a in (k, w, w1, w2))
    return np.asarray(
        (1.0 - k_ * w1_ / (2.0 * w_)) ** 2 - 0.25 * w1_**2 * (1.0 / w_ + 0.25) + 0.5 * w2_, dtype=np.float64
    )


def svi_g(k: ArrayLike, p: SVIParams) -> Array:
    w, w1, w2 = svi_derivatives(k, p)
    return durrleman_g(k, w, w1, w2)


def svi_butterfly_violations(k: ArrayLike, p: SVIParams, tol: float = 0.0) -> Array:
    """Return the log-moneyness values where g(k) is below -tol."""
    k_ = np.asarray(k, dtype=np.float64)
    return k_[svi_g(k_, p) < -tol]


def _starts(k: Array, w: Array, n: int, rng: np.random.Generator) -> list[Array]:
    span = float(k.max() - k.min())
    wmax = float(w.max())
    out = []
    for _ in range(n):
        rho = rng.uniform(-0.8, 0.8)
        sigma = float(np.exp(rng.uniform(np.log(0.02), np.log(max(span, 0.1)))))
        m = rng.uniform(k.min(), k.max())
        b = rng.uniform(0.05, 1.0) * wmax / max(span, 0.1)
        a = max(float(w.min()) - b * sigma * np.sqrt(1.0 - rho**2), -0.5 * wmax) + 0.0
        out.append(np.array([a, b, rho, m, sigma]))
    return out


def fit_svi(
    k: ArrayLike,
    w: ArrayLike,
    weights: ArrayLike | None = None,
    n_starts: int = 12,
    seed: int = 0,
) -> SVIParams:
    """Weighted least squares fit of one raw SVI slice from several random starts.

    The constraints are b >= 0, |rho| < 1, sigma > 0 and a + b sigma sqrt(1 - rho^2) >= 0.
    """
    k_ = np.asarray(k, dtype=np.float64)
    w_ = np.asarray(w, dtype=np.float64)
    wt = np.ones_like(w_) if weights is None else np.asarray(weights, dtype=np.float64)
    wt = wt / wt.sum()
    span = float(k_.max() - k_.min())
    wmax = float(w_.max())

    def loss(x: Array) -> float:
        model = svi_total_variance(k_, SVIParams(*x))
        return float(np.sum(wt * (model - w_) ** 2)) / wmax**2

    cons = [{"type": "ineq", "fun": lambda x: x[0] + x[1] * x[4] * np.sqrt(1.0 - x[2] ** 2)}]
    bounds = [
        (-wmax, wmax),
        (1e-6, 20.0 * wmax / max(span, 0.1)),
        (-0.999, 0.999),
        (k_.min() - span, k_.max() + span),
        (1e-3, 2.0 * span + 1.0),
    ]
    rng = np.random.default_rng(seed)
    best: Array | None = None
    best_loss = np.inf
    for x0 in _starts(k_, w_, n_starts, rng):
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(
            loss, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500, "ftol": 1e-14}
        )
        x = np.asarray(res.x, dtype=np.float64)
        if x[0] + x[1] * x[4] * np.sqrt(1.0 - x[2] ** 2) < -1e-9:
            continue
        val = loss(x)
        if val < best_loss:
            best, best_loss = x, val
    if best is None:
        raise RuntimeError("SVI fit found no feasible solution")
    return SVIParams(*(float(v) for v in best))
