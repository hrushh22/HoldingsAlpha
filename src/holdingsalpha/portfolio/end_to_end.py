"""Differentiable mean-variance layers for decision-focused learning.

The objective is min gamma w'Sigma w - mu'w. The equality constrained layer solves the
KKT system and differentiates it with the implicit function theorem. The box constrained
layer unrolls projected gradient steps and differentiates them in reverse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class LayerParams:
    gamma: float
    a: Array | None = None  # equality constraints a w = b
    b: Array | None = None
    lower: float | Array = -np.inf
    upper: float | Array = np.inf
    n_iter: int = 500


class EqualityMeanVarianceLayer:
    """Closed-form layer with linear equality constraints."""

    def __init__(self) -> None:
        self._kkt: Array | None = None
        self._z: Array | None = None
        self._n = 0
        self._gamma = 0.0

    def forward(self, mu: Array, sigma: Array, params: LayerParams) -> Array:
        n = mu.shape[0]
        a = params.a if params.a is not None else np.zeros((0, n))
        b = params.b if params.b is not None else np.zeros(a.shape[0])
        m = a.shape[0]
        kkt = np.zeros((n + m, n + m))
        kkt[:n, :n] = 2.0 * params.gamma * sigma
        kkt[:n, n:] = a.T
        kkt[n:, :n] = a
        z = np.linalg.solve(kkt, np.concatenate([mu, b]))
        self._kkt, self._z, self._n, self._gamma = kkt, z, n, params.gamma
        return np.asarray(z[:n], dtype=np.float64)

    def backward_all(self, dl_dw: Array) -> tuple[Array, Array]:
        """Gradients with respect to mu and to Sigma (entrywise, without symmetrisation)."""
        if self._kkt is None or self._z is None:
            raise RuntimeError("forward must be called first")
        n = self._n
        rhs = np.concatenate([dl_dw, np.zeros(self._kkt.shape[0] - n)])
        u = np.linalg.solve(self._kkt.T, rhs)
        dmu = u[:n]
        dsigma = -2.0 * self._gamma * np.outer(u[:n], self._z[:n])
        return np.asarray(dmu, dtype=np.float64), np.asarray(dsigma, dtype=np.float64)

    def backward(self, dl_dw: Array) -> Array:
        return self.backward_all(dl_dw)[0]


class BoxMeanVarianceLayer:
    """Projected gradient layer with box constraints, differentiated through the unrolled steps."""

    def __init__(self) -> None:
        self._masks: list[Array] = []
        self._step = 0.0
        self._sigma: Array | None = None
        self._gamma = 0.0

    def forward(self, mu: Array, sigma: Array, params: LayerParams) -> Array:
        lam = float(np.linalg.eigvalsh((sigma + sigma.T) / 2.0).max())
        step = 1.0 / (2.0 * params.gamma * lam)
        w = np.clip(np.zeros_like(mu), params.lower, params.upper)
        masks: list[Array] = []
        for _ in range(params.n_iter):
            z = w - step * (2.0 * params.gamma * sigma @ w - mu)
            masks.append(((z > params.lower) & (z < params.upper)).astype(np.float64))
            w = np.clip(z, params.lower, params.upper)
        self._masks, self._step, self._sigma, self._gamma = masks, step, sigma, params.gamma
        return np.asarray(w, dtype=np.float64)

    def backward(self, dl_dw: Array) -> Array:
        if self._sigma is None:
            raise RuntimeError("forward must be called first")
        n = dl_dw.shape[0]
        jac = np.eye(n) - self._step * 2.0 * self._gamma * self._sigma
        g = dl_dw.copy()
        dmu = np.zeros(n)
        for mask in reversed(self._masks):
            gm = mask * g
            dmu += self._step * gm
            g = jac.T @ gm
        return dmu
