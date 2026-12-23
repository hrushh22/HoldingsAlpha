"""Arbitrage against a Uniswap v3 pool and identification of CEX-DEX swaps."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

from holdingsalpha.crypto.defi.univ3 import (
    sqrt_price_x96_to_price,
    swap_exact_in,
)


@dataclass(frozen=True)
class PoolState:
    """A pool inside one tick range. Prices are raw token1 per token0."""

    liquidity: float
    sqrt_price: float
    fee: float
    sqrt_lower: float = 0.0
    sqrt_upper: float = math.inf

    @property
    def price(self) -> float:
        return self.sqrt_price * self.sqrt_price


@dataclass(frozen=True)
class ArbResult:
    """Outcome of an arbitrage trade. Direction is the pool side the trader takes.

    zero_for_one means the trader sells token0 into the pool. Profit is in token1
    valued at the external price. Amounts are zero when no trade is profitable.
    """

    zero_for_one: bool
    amount_in: float
    amount_out: float
    fee_paid: float
    new_state: PoolState
    profit: float


def arbitrage_trade(state: PoolState, external_price: float) -> ArbResult:
    """Trade that moves the pool to the external price net of the fee.

    The pool is a constant product curve inside its range. The trader stops
    when the marginal price after the fee equals the external price. The trade
    is cut at the range edge if the target lies outside the range.
    """
    gamma = 1.0 - state.fee
    p = state.price
    if external_price > p / gamma:
        zero_for_one = False
        target = math.sqrt(external_price * gamma)
        target = min(target, state.sqrt_upper)
    elif external_price < p * gamma:
        zero_for_one = True
        target = math.sqrt(external_price / gamma)
        target = max(target, state.sqrt_lower)
    else:
        return ArbResult(False, 0.0, 0.0, 0.0, state, 0.0)
    step = swap_exact_in(state.liquidity, state.sqrt_price, math.inf, zero_for_one, state.fee, target)
    new_state = PoolState(state.liquidity, step.sqrt_price_next, state.fee, state.sqrt_lower, state.sqrt_upper)
    if zero_for_one:
        profit = step.amount_out - step.amount_in * external_price
    else:
        profit = step.amount_out * external_price - step.amount_in
    return ArbResult(zero_for_one, step.amount_in, step.amount_out, step.fee_amount, new_state, profit)


def flag_cex_dex_swaps(
    swaps: pl.DataFrame,
    reference: pl.DataFrame,
    decimals0: int,
    decimals1: int,
    fee: float,
) -> pl.DataFrame:
    """Flag swaps that trade in the direction of a pool to reference price gap.

    swaps needs block_number, log_index, amount0, amount1 and sqrt_price_x96 as
    decoded by decode_swaps. reference needs block_number and ref_price, the
    centralised exchange price of token0 in token1 in the same decimal adjusted
    orientation as the pool. The pool price before a swap is the price after the
    previous swap. A swap is a candidate when the gap exceeds the fee band and
    the swap moves the pool toward the reference. Output adds pre_price, gap
    (log of reference over pool), is_arb and profit (token1 at the reference).
    """
    df = (
        swaps.sort(["block_number", "log_index"])
        .join(reference.select("block_number", "ref_price"), on="block_number", how="left")
        .with_columns(
            pl.col("sqrt_price_x96")
            .map_elements(
                lambda s: sqrt_price_x96_to_price(s, decimals0, decimals1),
                return_dtype=pl.Float64,
            )
            .alias("post_price")
        )
    )
    df = df.with_columns(pl.col("post_price").shift(1).alias("pre_price"))
    band = -math.log1p(-fee)
    buys_token0 = pl.col("amount0") < 0  # pool pays out token0 so its price rises
    df = df.with_columns(
        (pl.col("ref_price") / pl.col("pre_price")).log().alias("gap"),
    ).with_columns(
        (pl.when(buys_token0).then(pl.col("gap") > band).otherwise(pl.col("gap") < -band).fill_null(False)).alias(
            "is_arb"
        ),
        (-pl.col("amount0") / 10.0**decimals0 * pl.col("ref_price") - pl.col("amount1") / 10.0**decimals1).alias(
            "profit"
        ),
    )
    return df


def arb_share(flagged: pl.DataFrame) -> float:
    """Fraction of swaps flagged as likely arbitrage."""
    n = flagged.height
    return float(np.nan) if n == 0 else float(flagged["is_arb"].sum()) / n
