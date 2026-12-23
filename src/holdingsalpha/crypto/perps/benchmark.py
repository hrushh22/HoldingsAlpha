"""No-arbitrage perpetual futures benchmark of He, Manela, Ross and von Wachter (arXiv 2212.06888).

The funding rate paid per period is phi(p) = kappa * p + clamp(iota - kappa * p, -gamma, gamma)
where p = (F - S) / F is the premium of the perpetual F over spot S. With risk free rate r per
period the frictionless price is F = S / (1 - p*) where phi(p*) = r. All rates are per funding period.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


def funding_function(p: F64, kappa: float, iota: float, gamma: float) -> F64:
    """Funding rate as a function of the premium, with the interest component clamped to +-gamma."""
    return np.asarray(kappa * p + np.clip(iota - kappa * p, -gamma, gamma), dtype=np.float64)


def premium_bounds(r: float, kappa: float, iota: float, gamma: float) -> tuple[float, float]:
    """Interval of premiums p with funding_function(p) equal to r. A single point unless r equals iota."""
    if r > iota:
        p = (r + gamma) / kappa
        return p, p
    if r < iota:
        p = (r - gamma) / kappa
        return p, p
    return (iota - gamma) / kappa, (iota + gamma) / kappa


def benchmark_bounds(spot: F64, r: float, kappa: float, iota: float, gamma: float) -> tuple[F64, F64]:
    """Lower and upper no-arbitrage perpetual price. They coincide unless r equals iota."""
    lo_p, hi_p = premium_bounds(r, kappa, iota, gamma)
    return spot / (1.0 - lo_p), spot / (1.0 - hi_p)


def benchmark_price(spot: F64, r: float, kappa: float = 1.0, iota: float = 1e-4, gamma: float = 5e-4) -> F64:
    """Benchmark perpetual price. At the knife edge r = iota the midpoint of the band is returned."""
    lo, hi = benchmark_bounds(spot, r, kappa, iota, gamma)
    return np.asarray((lo + hi) / 2.0, dtype=np.float64)


def deviation_bps(perp: F64, spot: F64, r: float, kappa: float = 1.0, iota: float = 1e-4, gamma: float = 5e-4) -> F64:
    """Observed perpetual price minus the benchmark, in basis points of the benchmark.

    Inside the no-arbitrage band (only possible when r equals iota) the deviation is zero.
    """
    lo, hi = benchmark_bounds(spot, r, kappa, iota, gamma)
    below = perp < lo
    above = perp > hi
    ref = np.where(below, lo, np.where(above, hi, perp))
    return np.asarray((perp - ref) / ref * 1e4, dtype=np.float64)
