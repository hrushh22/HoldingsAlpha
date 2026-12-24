"""Heston paths with the Andersen (2008) quadratic exponential scheme for the variance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from holdingsalpha.hedging.heston import HestonParams

Array = NDArray[np.float64]

PSI_C = 1.5


@dataclass(frozen=True)
class Paths:
    """Prices and variances on the hedge dates. Shape (n_paths, n_steps + 1)."""

    S: Array
    v: Array
    dt: float


def qe_step(v: Array, dt: float, p: HestonParams, z: Array, u: Array) -> Array:
    """One QE step for the variance given a normal draw z and a uniform draw u."""
    e = np.exp(-p.kappa * dt)
    m = p.theta + (v - p.theta) * e
    s2 = v * p.xi**2 * e / p.kappa * (1.0 - e) + p.theta * p.xi**2 / (2.0 * p.kappa) * (1.0 - e) ** 2
    psi = s2 / np.maximum(m * m, 1e-300)
    out = np.empty_like(v)
    lo = psi <= PSI_C
    inv = 2.0 / psi[lo]
    b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
    a = m[lo] / (1.0 + b2)
    out[lo] = a * (np.sqrt(b2) + z[lo]) ** 2
    hi = ~lo
    pp = (psi[hi] - 1.0) / (psi[hi] + 1.0)
    beta = (1.0 - pp) / m[hi]
    uh = u[hi]
    out[hi] = np.where(uh <= pp, 0.0, np.log((1.0 - pp) / np.maximum(1.0 - uh, 1e-300)) / beta)
    return out


def simulate(p: HestonParams, S0: float, T: float, n_steps: int, n_paths: int, seed: int, substeps: int = 4) -> Paths:
    """Simulate log price with the central QE drift (gamma1 = gamma2 = 1/2) under the zero rate forward measure."""
    rng = np.random.default_rng(seed)
    dt = T / (n_steps * substeps)
    g1 = g2 = 0.5
    k0 = -p.rho * p.kappa * p.theta / p.xi * dt
    k1 = g1 * dt * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi
    k2 = g2 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
    k3 = g1 * dt * (1.0 - p.rho**2)
    k4 = g2 * dt * (1.0 - p.rho**2)
    x = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, p.v0)
    S = np.empty((n_paths, n_steps + 1))
    V = np.empty((n_paths, n_steps + 1))
    S[:, 0], V[:, 0] = S0, p.v0
    for i in range(n_steps):
        for _ in range(substeps):
            zv, zx = rng.standard_normal(n_paths), rng.standard_normal(n_paths)
            u = rng.uniform(size=n_paths)
            vn = qe_step(v, dt, p, zv, u)
            x = x + k0 + k1 * v + k2 * vn + np.sqrt(np.maximum(k3 * v + k4 * vn, 0.0)) * zx
            v = vn
        S[:, i + 1], V[:, i + 1] = np.exp(x), v
    return Paths(S, V, T / n_steps)
