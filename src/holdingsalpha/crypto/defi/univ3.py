"""Uniswap v3 concentrated liquidity mathematics in floating point.

Prices are token1 per token0 in raw units unless a function takes decimals.
Square root prices are plain floats (not the X96 fixed point form).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Q96 = 2.0**96
TICK_BASE = 1.0001


def tick_to_price(tick: int, decimals0: int = 0, decimals1: int = 0) -> float:
    """Price of token0 in token1 at a tick, adjusted for token decimals."""
    return float(TICK_BASE**tick * 10.0 ** (decimals0 - decimals1))


def price_to_tick(price: float, decimals0: int = 0, decimals1: int = 0) -> int:
    """Largest tick whose price is at most the given decimal adjusted price."""
    raw = price * 10.0 ** (decimals1 - decimals0)
    return math.floor(math.log(raw) / math.log(TICK_BASE) + 1e-9)


def tick_to_sqrt_price(tick: int) -> float:
    """Raw square root price at a tick."""
    return float(TICK_BASE ** (tick / 2.0))


def sqrt_price_to_tick(sqrt_price: float) -> int:
    """Largest tick whose square root price is at most the given one."""
    return math.floor(2.0 * math.log(sqrt_price) / math.log(TICK_BASE) + 1e-9)


def sqrt_price_x96_to_sqrt_price(sqrt_price_x96: float) -> float:
    """Convert the pool fixed point value to a plain square root price."""
    return sqrt_price_x96 / Q96


def sqrt_price_x96_to_price(sqrt_price_x96: float, decimals0: int, decimals1: int) -> float:
    """Decimal adjusted price of token0 in token1 from a pool sqrtPriceX96."""
    s = sqrt_price_x96 / Q96
    return s * s * 10.0 ** (decimals0 - decimals1)


def price_to_sqrt_price_x96(price: float, decimals0: int, decimals1: int) -> float:
    """Inverse of sqrt_price_x96_to_price."""
    return math.sqrt(price * 10.0 ** (decimals1 - decimals0)) * Q96


def amounts_from_liquidity(
    liquidity: float, sqrt_price: float, sqrt_lower: float, sqrt_upper: float
) -> tuple[float, float]:
    """Token0 and token1 held by a position of the given liquidity."""
    if not 0.0 < sqrt_lower < sqrt_upper:
        raise ValueError("need 0 < sqrt_lower < sqrt_upper")
    s = min(max(sqrt_price, sqrt_lower), sqrt_upper)
    amount0 = liquidity * (1.0 / s - 1.0 / sqrt_upper)
    amount1 = liquidity * (s - sqrt_lower)
    return amount0, amount1


def liquidity_from_amounts(
    amount0: float, amount1: float, sqrt_price: float, sqrt_lower: float, sqrt_upper: float
) -> float:
    """Largest liquidity that the offered amounts can fund in the range."""
    if not 0.0 < sqrt_lower < sqrt_upper:
        raise ValueError("need 0 < sqrt_lower < sqrt_upper")
    if sqrt_price <= sqrt_lower:
        return amount0 / (1.0 / sqrt_lower - 1.0 / sqrt_upper)
    if sqrt_price >= sqrt_upper:
        return amount1 / (sqrt_upper - sqrt_lower)
    l0 = amount0 / (1.0 / sqrt_price - 1.0 / sqrt_upper)
    l1 = amount1 / (sqrt_price - sqrt_lower)
    return min(l0, l1)


def position_value(liquidity: float, sqrt_price: float, sqrt_lower: float, sqrt_upper: float) -> float:
    """Value of a position in token1 at the pool price."""
    a0, a1 = amounts_from_liquidity(liquidity, sqrt_price, sqrt_lower, sqrt_upper)
    return a0 * sqrt_price * sqrt_price + a1


@dataclass(frozen=True)
class SwapStep:
    """Result of a swap inside one range. Fee is part of amount_in."""

    amount_in: float
    amount_out: float
    fee_amount: float
    sqrt_price_next: float
    reached_target: bool


def swap_exact_in(
    liquidity: float,
    sqrt_price: float,
    amount_in: float,
    zero_for_one: bool,
    fee: float,
    sqrt_target: float | None = None,
) -> SwapStep:
    """Swap an exact input amount (fee included) within a single range.

    If a target square root price is given and the input would pass it the
    swap stops at the target and only the needed input is used.
    """
    if not 0.0 <= fee < 1.0:
        raise ValueError("fee must be in [0, 1)")
    net = amount_in * (1.0 - fee)
    if zero_for_one:
        nxt = liquidity * sqrt_price / (liquidity + net * sqrt_price)
        capped = sqrt_target is not None and nxt < sqrt_target
        if capped:
            assert sqrt_target is not None
            nxt = sqrt_target
        used_net = liquidity * (1.0 / nxt - 1.0 / sqrt_price)
        out = liquidity * (sqrt_price - nxt)
    else:
        nxt = sqrt_price + net / liquidity
        capped = sqrt_target is not None and nxt > sqrt_target
        if capped:
            assert sqrt_target is not None
            nxt = sqrt_target
        used_net = liquidity * (nxt - sqrt_price)
        out = liquidity * (1.0 / sqrt_price - 1.0 / nxt)
    gross = used_net / (1.0 - fee)
    return SwapStep(gross, out, gross - used_net, nxt, capped)


def swap_exact_out(
    liquidity: float,
    sqrt_price: float,
    amount_out: float,
    zero_for_one: bool,
    fee: float,
) -> SwapStep:
    """Swap for an exact output amount within a single range.

    Raises ValueError when the range cannot supply the requested output.
    """
    if not 0.0 <= fee < 1.0:
        raise ValueError("fee must be in [0, 1)")
    if zero_for_one:
        nxt = sqrt_price - amount_out / liquidity
        if nxt <= 0.0:
            raise ValueError("output exceeds the available liquidity")
        net = liquidity * (1.0 / nxt - 1.0 / sqrt_price)
    else:
        denom = liquidity - amount_out * sqrt_price
        if denom <= 0.0:
            raise ValueError("output exceeds the available liquidity")
        nxt = liquidity * sqrt_price / denom
        net = liquidity * (nxt - sqrt_price)
    gross = net / (1.0 - fee)
    return SwapStep(gross, amount_out, gross - net, nxt, False)
