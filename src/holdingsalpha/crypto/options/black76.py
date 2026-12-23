"""Vectorised Black-76 prices and Greeks plus helpers for coin-denominated (inverse) options."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

Array = NDArray[np.float64]

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))


def _prep(*args: ArrayLike) -> tuple[Array, ...]:
    return tuple(np.asarray(a, dtype=np.float64) for a in np.broadcast_arrays(*args))


def _d1_d2(F: Array, K: Array, T: Array, sigma: Array) -> tuple[Array, Array, NDArray[np.bool_]]:
    """Return d1 and d2 and a mask of points where the model is non degenerate."""
    ok = (T > 0.0) & (sigma > 0.0) & (F > 0.0) & (K > 0.0)
    safe_T = np.where(ok, T, 1.0)
    safe_sigma = np.where(ok, sigma, 1.0)
    v = safe_sigma * np.sqrt(safe_T)
    d1 = (np.log(np.where(ok, F, 1.0) / np.where(ok, K, 1.0)) + 0.5 * v * v) / v
    return d1, d1 - v, ok


def pdf(x: Array) -> Array:
    """Standard normal density."""
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def price(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, is_call: ArrayLike, df: ArrayLike = 1.0) -> Array:
    """Black-76 price in quote currency units. At zero time or volatility it is the discounted intrinsic value."""
    F_, K_, T_, s_, c_, df_ = _prep(F, K, T, sigma, is_call, df)
    call = c_.astype(bool)
    d1, d2, ok = _d1_d2(F_, K_, T_, s_)
    call_px = F_ * ndtr(d1) - K_ * ndtr(d2)
    put_px = K_ * ndtr(-d2) - F_ * ndtr(-d1)
    intrinsic = np.where(call, np.maximum(F_ - K_, 0.0), np.maximum(K_ - F_, 0.0))
    return np.asarray(df_ * np.where(ok, np.where(call, call_px, put_px), intrinsic), dtype=np.float64)


def delta(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, is_call: ArrayLike, df: ArrayLike = 1.0) -> Array:
    """Sensitivity of the price to the forward."""
    F_, K_, T_, s_, c_, df_ = _prep(F, K, T, sigma, is_call, df)
    call = c_.astype(bool)
    d1, _, ok = _d1_d2(F_, K_, T_, s_)
    smooth = np.where(call, ndtr(d1), ndtr(d1) - 1.0)
    step = np.where(call, (F_ > K_).astype(np.float64), -(F_ < K_).astype(np.float64))
    return np.asarray(df_ * np.where(ok, smooth, step), dtype=np.float64)


def gamma(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, df: ArrayLike = 1.0) -> Array:
    """Second derivative of the price in the forward (same for calls and puts)."""
    F_, K_, T_, s_, df_ = _prep(F, K, T, sigma, df)
    d1, _, ok = _d1_d2(F_, K_, T_, s_)
    denom = np.where(ok, F_ * s_ * np.sqrt(np.where(ok, T_, 1.0)), 1.0)
    return np.asarray(np.where(ok, df_ * pdf(d1) / denom, 0.0), dtype=np.float64)


def vega(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, df: ArrayLike = 1.0) -> Array:
    """Sensitivity of the price to volatility per 1.00 of volatility."""
    F_, K_, T_, s_, df_ = _prep(F, K, T, sigma, df)
    d1, _, ok = _d1_d2(F_, K_, T_, s_)
    return np.asarray(np.where(ok, df_ * F_ * pdf(d1) * np.sqrt(np.where(ok, T_, 0.0)), 0.0), dtype=np.float64)


def theta(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, is_call: ArrayLike, df: ArrayLike = 1.0) -> Array:
    """Calendar time decay per year at a fixed forward. The rate is implied by the discount factor."""
    F_, K_, T_, s_, c_, df_ = _prep(F, K, T, sigma, is_call, df)
    d1, _, ok = _d1_d2(F_, K_, T_, s_)
    safe_T = np.where(ok, T_, 1.0)
    rate = -np.log(df_) / safe_T
    decay = -df_ * F_ * pdf(d1) * s_ / (2.0 * np.sqrt(safe_T))
    val = decay + rate * price(F_, K_, T_, s_, c_, df_)
    return np.asarray(np.where(ok, val, 0.0), dtype=np.float64)


def usd_to_coin(price_usd: ArrayLike, underlying: ArrayLike) -> Array:
    """Convert a USD option price into units of the underlying coin."""
    p, u = _prep(price_usd, underlying)
    return p / u


def coin_to_usd(price_coin: ArrayLike, underlying: ArrayLike) -> Array:
    """Convert an option price quoted in coin into USD."""
    p, u = _prep(price_coin, underlying)
    return p * u


def inverse_delta(
    F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike, is_call: ArrayLike, df: ArrayLike = 1.0
) -> Array:
    """Coin delta of an option whose premium is quoted and paid in coin.

    The coin price is V/F so F times its derivative in F equals the USD delta minus the coin price.
    """
    F_, K_, T_, s_, c_, df_ = _prep(F, K, T, sigma, is_call, df)
    usd_delta = delta(F_, K_, T_, s_, c_, df_)
    return np.asarray(usd_delta - price(F_, K_, T_, s_, c_, df_) / F_, dtype=np.float64)
