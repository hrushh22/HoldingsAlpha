"""Semi-analytic Heston prices and a least squares calibration on implied volatility.

The characteristic function uses the little trap form of Albrecher et al. (2007), which keeps the
complex logarithm on its principal branch. Calls come from the Lewis (2001) single integral. Rates
are zero and prices are on the forward, as for Deribit options quoted on the future.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad_vec
from scipy.optimize import least_squares

from holdingsalpha.crypto.options.iv import implied_volatility

Array = NDArray[np.float64]
CArray = NDArray[np.complex128]


@dataclass(frozen=True)
class HestonParams:
    """Mean reversion kappa, long run variance theta, vol of variance xi, correlation rho and spot variance v0."""

    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float

    def as_array(self) -> Array:
        return np.array([self.kappa, self.theta, self.xi, self.rho, self.v0], dtype=np.float64)

    def feller(self) -> float:
        """2 kappa theta / xi^2. Below one the variance can touch zero."""
        return 2.0 * self.kappa * self.theta / self.xi**2


def char_fn(u: ArrayLike, T: float, p: HestonParams) -> CArray:
    """E[exp(i u log(S_T / F))] in the little trap form. u may be complex."""
    u_ = np.asarray(u, dtype=np.complex128)
    iu = 1j * u_
    beta = p.kappa - p.rho * p.xi * iu
    d = np.sqrt(beta * beta + p.xi**2 * (iu + u_ * u_))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    c = p.kappa * p.theta / p.xi**2 * ((beta - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    dd = (beta - d) / p.xi**2 * (1.0 - e) / (1.0 - g * e)
    return np.asarray(np.exp(c + dd * p.v0), dtype=np.complex128)


def call_price(F: float, K: ArrayLike, T: float, p: HestonParams) -> Array:
    """Lewis formula C = F - sqrt(F K) / pi * int_0^inf Re[exp(i u x) phi(u - i/2)] / (u^2 + 1/4) du.

    Here x = log(F / K).
    """
    k_ = np.atleast_1d(np.asarray(K, dtype=np.float64))
    x = np.log(F / k_)

    def integrand(u: float) -> Array:
        phi = char_fn(u - 0.5j, T, p)
        return np.asarray(np.real(np.exp(1j * u * x) * phi) / (u * u + 0.25), dtype=np.float64)

    val, _ = quad_vec(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-10, limit=400)
    out = F - np.sqrt(F * k_) / np.pi * np.asarray(val, dtype=np.float64)
    lower = np.maximum(F - k_, 0.0)
    return np.asarray(np.clip(out, lower, F), dtype=np.float64)


def implied_vols(F: float, K: ArrayLike, T: float, p: HestonParams) -> Array:
    """Black implied vols of Heston prices. Out of the money calls and puts by parity for accuracy."""
    k_ = np.atleast_1d(np.asarray(K, dtype=np.float64))
    c = call_price(F, k_, T, p)
    is_call = k_ >= F
    px = np.where(is_call, c, c - F + k_)
    return implied_volatility(px, F, k_, T, is_call)


def average_variance(T: float, p: HestonParams) -> float:
    """Expected average variance over [0, T]. It is the Black-Scholes limit as xi goes to zero."""
    return float(p.theta + (p.v0 - p.theta) * (1.0 - np.exp(-p.kappa * T)) / (p.kappa * T))


@dataclass(frozen=True)
class CalibrationTarget:
    """Implied vols on a strike grid per expiry, in log forward moneyness."""

    T: Array
    k: list[Array]
    iv: list[Array]


@dataclass(frozen=True)
class CalibrationResult:
    params: HestonParams
    rmse: float
    per_expiry_rmse: Array
    n_points: int


_LO = np.array([0.05, 0.005, 0.05, -0.99, 0.005])
_HI = np.array([25.0, 3.0, 8.0, 0.99, 3.0])


def _residuals(x: Array, tgt: CalibrationTarget) -> Array:
    p = HestonParams(*(float(v) for v in x))
    out = []
    for T, k, iv in zip(tgt.T, tgt.k, tgt.iv, strict=True):
        model = implied_vols(1.0, np.exp(k), float(T), p)
        out.append(np.where(np.isfinite(model), model - iv, 1.0))
    return np.concatenate(out)


def calibrate(tgt: CalibrationTarget, starts: list[Array] | None = None) -> CalibrationResult:
    """Least squares on implied vol from several starts. Returns the best fit."""
    atm = float(np.mean([np.interp(0.0, k, iv) for k, iv in zip(tgt.k, tgt.iv, strict=True)]))
    v = atm * atm
    if starts is None:
        starts = [
            np.array([2.0, v, 1.0, -0.2, v]),
            np.array([5.0, v, 2.0, 0.0, v]),
            np.array([1.0, v, 0.6, -0.5, v]),
        ]
    best = None
    for x0 in starts:
        r = least_squares(_residuals, np.clip(x0, _LO, _HI), bounds=(_LO, _HI), args=(tgt,), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    assert best is not None
    p = HestonParams(*(float(v) for v in best.x))
    res = _residuals(best.x, tgt)
    sizes = np.cumsum([0] + [len(k) for k in tgt.k])
    per = np.array([np.sqrt(np.mean(res[a:b] ** 2)) for a, b in zip(sizes[:-1], sizes[1:], strict=True)])
    return CalibrationResult(p, float(np.sqrt(np.mean(res**2))), per, int(res.size))
