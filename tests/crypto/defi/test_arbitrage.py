from __future__ import annotations

import math

import polars as pl
import pytest

from holdingsalpha.crypto.defi import arbitrage, univ3


def test_arbitrage_moves_pool_to_fee_band_edge() -> None:
    state = arbitrage.PoolState(1_000_000.0, math.sqrt(2000.0), 0.003)
    res = arbitrage.arbitrage_trade(state, 2020.0)
    assert not res.zero_for_one
    assert res.new_state.price == pytest.approx(2020.0 * 0.997)
    assert res.profit > 0
    # after the trade no further profit remains
    again = arbitrage.arbitrage_trade(res.new_state, 2020.0)
    assert again.amount_in == 0.0 and again.profit == 0.0


def test_arbitrage_sell_side() -> None:
    state = arbitrage.PoolState(1_000_000.0, math.sqrt(2000.0), 0.003)
    res = arbitrage.arbitrage_trade(state, 1980.0)
    assert res.zero_for_one
    assert res.new_state.price == pytest.approx(1980.0 / 0.997)
    assert res.profit > 0


def test_no_trade_inside_band() -> None:
    state = arbitrage.PoolState(1e6, math.sqrt(2000.0), 0.003)
    res = arbitrage.arbitrage_trade(state, 2003.0)
    assert res.amount_in == 0.0
    assert res.new_state == state


def test_profit_matches_closed_form_no_fee() -> None:
    liq, p, ext = 1e6, 2000.0, 2100.0
    res = arbitrage.arbitrage_trade(arbitrage.PoolState(liq, math.sqrt(p), 0.0), ext)
    # profit = L t^2 / s - 2 L t + L s with s = sqrt(p) and t = sqrt(ext)
    assert res.profit == pytest.approx(liq * (math.sqrt(ext) - math.sqrt(p)) ** 2 / math.sqrt(p))


def test_range_edge_cuts_trade() -> None:
    state = arbitrage.PoolState(1e6, math.sqrt(2000.0), 0.0, math.sqrt(1900.0), math.sqrt(2050.0))
    res = arbitrage.arbitrage_trade(state, 3000.0)
    assert res.new_state.sqrt_price == pytest.approx(math.sqrt(2050.0))


def test_flag_cex_dex_swaps() -> None:
    d0, d1, fee = 0, 0, 0.003
    prices = [100.0, 101.0, 100.5]
    swaps = pl.DataFrame(
        {
            "block_number": [1, 2, 3],
            "log_index": [0, 0, 0],
            "amount0": [-1.0, 1.0, -1.0],
            "amount1": [100.0, -101.0, 100.5],
            "sqrt_price_x96": [univ3.price_to_sqrt_price_x96(p, d0, d1) for p in prices],
        }
    )
    ref = pl.DataFrame({"block_number": [1, 2, 3], "ref_price": [100.0, 102.0, 100.5]})
    out = arbitrage.flag_cex_dex_swaps(swaps, ref, d0, d1, fee)
    # swap 2 sells token0 into the pool (price down) while ref is above pool 101 / 102 gap ~0.99% so wrong way
    # swap 3 buys token0 from the pool (price up) with ref 100.5 below pool 101 so wrong way
    assert out["is_arb"].to_list() == [False, False, False]
    ref2 = pl.DataFrame({"block_number": [1, 2, 3], "ref_price": [100.0, 99.0, 102.0]})
    out2 = arbitrage.flag_cex_dex_swaps(swaps, ref2, d0, d1, fee)
    assert out2["is_arb"].to_list() == [False, True, True]
    assert out2["profit"][1] == pytest.approx(-1.0 * 99.0 + 101.0)
    assert arbitrage.arb_share(out2) == pytest.approx(2 / 3)
