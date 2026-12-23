"""SSVI surface with a power-law phi and the Gatheral-Jacquier sufficient no-arbitrage conditions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from holdingsalpha.crypto.options.svi import durrleman_g

Array = NDArray[np.float64]


@dataclass(frozen=True)
class SSVIFit:
    """Fitted surface: shared rho, eta and gamma and one ATM total variance theta per expiry."""

    rho: float
    eta: float
    gamma: float
    t: Array
    theta: Array

    def total_variance(self, k: ArrayLike) -> Array:
        """Total variance on a common log-moneyness grid with one row per expiry."""
        return ssvi_total_variance(
            np.asarray(k, dtype=np.float64)[None, :], self.theta[:, None], self.rho, self.eta, self.gamma
        )


def ssvi_phi(theta: ArrayLike, eta: float, gamma: float) -> Array:
    """Power-law curvature function eta / (theta^gamma (1 + theta)^(1 - gamma))."""
    th = np.asarray(theta, dtype=np.float64)
    return np.asarray(eta / (th**gamma * (1.0 + th) ** (1.0 - gamma)), dtype=np.float64)


def ssvi_total_variance(k: ArrayLike, theta: ArrayLike, rho: float, eta: float, gamma: float) -> Array:
    """w(k, theta) = theta / 2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))."""
    k_ = np.asarray(k, dtype=np.float64)
    th = np.asarray(theta, dtype=np.float64)
    phi = ssvi_phi(th, eta, gamma)
    return np.asarray(
        0.5 * th * (1.0 + rho * phi * k_ + np.sqrt((phi * k_ + rho) ** 2 + 1.0 - rho**2)), dtype=np.float64
    )


def ssvi_g(k: ArrayLike, theta: ArrayLike, rho: float, eta: float, gamma: float) -> Array:
    """Durrleman's g for an SSVI slice using closed form derivatives."""
    k_ = np.asarray(k, dtype=np.float64)
    th = np.asarray(theta, dtype=np.float64)
    phi = ssvi_phi(th, eta, gamma)
    s = np.sqrt((phi * k_ + rho) ** 2 + 1.0 - rho**2)
    w = ssvi_total_variance(k_, th, rho, eta, gamma)
    w1 = 0.5 * th * phi * (rho + (phi * k_ + rho) / s)
    w2 = 0.5 * th * phi**2 * (1.0 - rho**2) / s**3
    return durrleman_g(k_, w, w1, w2)


def ssvi_conditions_hold(theta: ArrayLike, rho: float, eta: float, gamma: float) -> bool:
    """Sufficient conditions: theta increasing in t and eta (1 + |rho|) <= 2 for gamma in (0, 0.5]."""
    th = np.asarray(theta, dtype=np.float64)
    return bool(
        np.all(np.diff(th) >= 0.0)
        and np.all(th > 0.0)
        and abs(rho) < 1.0
        and eta > 0.0
        and 0.0 < gamma <= 0.5
        and eta * (1.0 + abs(rho)) <= 2.0 + 1e-9
    )


def calendar_arbitrage_check(k: ArrayLike, w: ArrayLike, tol: float = 1e-10) -> NDArray[np.bool_]:
    """Compare total variance across expiries at fixed k.

    The rows of w must follow increasing expiry. The result has one row per adjacent pair and is True
    where total variance falls with maturity. NaN entries never count as violations.
    """
    w_ = np.asarray(w, dtype=np.float64)
    k_ = np.asarray(k, dtype=np.float64)
    if w_.ndim != 2 or w_.shape[1] != k_.size:
        raise ValueError("w must have shape (n_expiries, len(k))")
    with np.errstate(invalid="ignore"):
        return np.asarray(w_[1:] < w_[:-1] - tol, dtype=np.bool_)


def fit_ssvi(
    k: list[Array],
    w: list[Array],
    t: ArrayLike,
    n_starts: int = 6,
    seed: int = 0,
) -> SSVIFit:
    """Fit rho, eta, gamma and theta per expiry with the sufficient no-arbitrage conditions as constraints."""
    t_ = np.asarray(t, dtype=np.float64)
    order = np.argsort(t_)
    ks = [np.asarray(k[i], dtype=np.float64) for i in order]
    ws = [np.asarray(w[i], dtype=np.float64) for i in order]
    t_ = t_[order]
    n = len(ks)
    atm = np.array([np.interp(0.0, kk[np.argsort(kk)], ww[np.argsort(kk)]) for kk, ww in zip(ks, ws, strict=True)])
    atm = np.maximum.accumulate(np.maximum(atm, 1e-6))
    scale = float(max(ww.max() for ww in ws))

    def loss(x: Array) -> float:
        rho, eta, gam = x[:3]
        total = 0.0
        for i in range(n):
            model = ssvi_total_variance(ks[i], x[3 + i], rho, eta, gam)
            total += float(np.mean((model - ws[i]) ** 2))
        return total / (n * scale**2)

    cons = [
        {"type": "ineq", "fun": lambda x: 2.0 - x[1] * (1.0 + x[0])},
        {"type": "ineq", "fun": lambda x: 2.0 - x[1] * (1.0 - x[0])},
        {"type": "ineq", "fun": lambda x: np.diff(x[3:])},
    ]
    bounds = [(-0.999, 0.999), (1e-3, 2.0), (1e-3, 0.5)] + [(1e-6, 2.0 * scale)] * n
    rng = np.random.default_rng(seed)
    best: Array | None = None
    best_loss = np.inf
    for j in range(n_starts):
        rho0 = -0.3 if j == 0 else rng.uniform(-0.7, 0.7)
        eta0 = 0.8 if j == 0 else rng.uniform(0.2, 1.2)
        gam0 = 0.4 if j == 0 else rng.uniform(0.1, 0.5)
        x0 = np.concatenate([[rho0, eta0, gam0], atm])
        res = minimize(
            loss, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500, "ftol": 1e-14}
        )
        x = np.asarray(res.x, dtype=np.float64)
        if not ssvi_conditions_hold(x[3:], float(x[0]), float(x[1]), float(x[2])):
            x[3:] = np.maximum.accumulate(x[3:])
            if not ssvi_conditions_hold(x[3:], float(x[0]), float(x[1]), float(x[2])):
                continue
        val = loss(x)
        if val < best_loss:
            best, best_loss = x, val
    if best is None:
        raise RuntimeError("SSVI fit found no feasible solution")
    return SSVIFit(float(best[0]), float(best[1]), float(best[2]), t_, best[3:].copy())
