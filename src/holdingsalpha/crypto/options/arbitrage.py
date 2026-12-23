"""Counting static arbitrage violations in raw option quotes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from holdingsalpha.crypto.options.ssvi import calendar_arbitrage_check

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class ChainViolations:
    """Violation counts for one expiry."""

    parity: int
    monotonic: int
    butterfly: int


def put_call_parity_violations(
    call: ArrayLike, put: ArrayLike, F: ArrayLike, K: ArrayLike, df: float = 1.0, tol: float = 0.0
) -> Mask:
    """True where call minus put differs from df (F - K) by more than tol. NaN quotes never count."""
    c, p, f, k = (np.asarray(a, dtype=np.float64) for a in (call, put, F, K))
    with np.errstate(invalid="ignore"):
        return np.asarray(np.abs(c - p - df * (f - k)) > tol, dtype=np.bool_)


def call_monotonic_violations(K: ArrayLike, call: ArrayLike, df: float = 1.0, tol: float = 0.0) -> Mask:
    """Call prices must fall in strike with slope between -df and 0. Entry i flags the pair (i, i+1)."""
    k, c = _sorted(K, call)
    slope = np.diff(c) / np.diff(k)
    with np.errstate(invalid="ignore"):
        return np.asarray((slope > tol) | (slope < -df - tol), dtype=np.bool_)


def butterfly_violations(K: ArrayLike, call: ArrayLike, tol: float = 0.0) -> Mask:
    """Call prices must be convex in strike. Entry i flags the interior strike i + 1."""
    k, c = _sorted(K, call)
    slope = np.diff(c) / np.diff(k)
    with np.errstate(invalid="ignore"):
        return np.asarray(np.diff(slope) < -tol, dtype=np.bool_)


def calendar_spread_violations(
    k_slices: list[Array], w_slices: list[Array], k_grid: ArrayLike, tol: float = 1e-10
) -> Mask:
    """Interpolate each expiry's total variance on k_grid and flag decreases across expiries.

    Slices are ordered by increasing expiry. Grid points outside a slice's quoted range are ignored.
    """
    grid = np.asarray(k_grid, dtype=np.float64)
    rows = []
    for kk, ww in zip(k_slices, w_slices, strict=True):
        order = np.argsort(kk)
        ks, ws = np.asarray(kk)[order], np.asarray(ww)[order]
        row = np.interp(grid, ks, ws)
        row[(grid < ks[0]) | (grid > ks[-1])] = np.nan
        rows.append(row)
    return calendar_arbitrage_check(grid, np.vstack(rows), tol)


def count_chain_violations(
    K: ArrayLike, call: ArrayLike, put: ArrayLike, F: float, df: float = 1.0, tol: float = 0.0
) -> ChainViolations:
    """Count parity monotonicity and butterfly violations for one expiry of USD priced quotes."""
    k = np.asarray(K, dtype=np.float64)
    c = np.asarray(call, dtype=np.float64)
    p = np.asarray(put, dtype=np.float64)
    return ChainViolations(
        parity=int(put_call_parity_violations(c, p, F, k, df, tol).sum()),
        monotonic=int(call_monotonic_violations(k, c, df, tol).sum()),
        butterfly=int(butterfly_violations(k, c, tol).sum()),
    )


def _sorted(K: ArrayLike, call: ArrayLike) -> tuple[Array, Array]:
    k = np.asarray(K, dtype=np.float64)
    c = np.asarray(call, dtype=np.float64)
    order = np.argsort(k)
    return k[order], c[order]
