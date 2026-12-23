"""Implied volatility from Black-76 prices with a safeguarded Newton solver."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from holdingsalpha.crypto.options import black76

Array = NDArray[np.float64]

SIGMA_MIN = 1e-8
SIGMA_MAX = 20.0


def implied_volatility(
    price: ArrayLike,
    F: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    is_call: ArrayLike,
    df: ArrayLike = 1.0,
    max_iter: int = 100,
) -> Array:
    """Solve for the Black-76 implied volatility. Prices outside the no-arbitrage bounds give NaN.

    Each step is Newton inside a bracket that bisection keeps shrinking so the solver cannot diverge.
    """
    p, f, k, t, c, d = (np.asarray(a, dtype=np.float64) for a in np.broadcast_arrays(price, F, K, T, is_call, df))
    shape = p.shape
    p, f, k, t, c, d = (a.ravel() for a in (p, f, k, t, c, d))
    call = c.astype(bool)

    intrinsic = d * np.where(call, np.maximum(f - k, 0.0), np.maximum(k - f, 0.0))
    upper = d * np.where(call, f, k)
    valid = np.isfinite(p) & (t > 0) & (f > 0) & (k > 0) & (d > 0) & (p > intrinsic) & (p < upper)

    out = np.full(p.shape, np.nan)
    if not valid.any():
        return out.reshape(shape)
    pv, fv, kv, tv, cv, dv = p[valid], f[valid], k[valid], t[valid], c[valid], d[valid]

    lo = np.full(pv.shape, SIGMA_MIN)
    hi = np.full(pv.shape, SIGMA_MAX)
    reachable = (black76.price(fv, kv, tv, lo, cv, dv) <= pv) & (black76.price(fv, kv, tv, hi, cv, dv) >= pv)

    x = np.clip(np.sqrt(2.0 * np.pi / tv) * pv / (dv * fv), 0.05, 5.0)
    for _ in range(max_iter):
        diff = black76.price(fv, kv, tv, x, cv, dv) - pv
        lo = np.where(diff < 0.0, x, lo)
        hi = np.where(diff >= 0.0, x, hi)
        vg = black76.vega(fv, kv, tv, x, dv)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = x - diff / vg
        bad = ~np.isfinite(step) | (step <= lo) | (step >= hi)
        new = np.where(bad, 0.5 * (lo + hi), step)
        done = np.abs(new - x) <= 1e-14 * np.maximum(1.0, x)
        x = new
        if done.all():
            break

    out[np.flatnonzero(valid)] = np.where(reachable, x, np.nan)
    return out.reshape(shape)
