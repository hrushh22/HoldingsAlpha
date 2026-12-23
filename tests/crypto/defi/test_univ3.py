from __future__ import annotations

import math

import pytest

from holdingsalpha.crypto.defi import univ3


def test_tick_zero_and_known_tick() -> None:
    assert univ3.tick_to_price(0) == 1.0
    assert univ3.tick_to_price(1) == pytest.approx(1.0001)
    # tick 200000 on a 6/18 decimals pair is about 4.85e8 raw, decimals shift by 1e-12
    assert univ3.tick_to_price(-200000, 6, 18) == pytest.approx(1.0001**-200000 * 1e-12)


def test_tick_round_trip() -> None:
    for tick in (-887272, -200000, -1, 0, 1, 12345, 200000):
        assert univ3.price_to_tick(univ3.tick_to_price(tick, 6, 18), 6, 18) == tick
        assert univ3.sqrt_price_to_tick(univ3.tick_to_sqrt_price(tick)) == tick


def test_sqrt_price_x96_decimals() -> None:
    # sqrtPriceX96 of 2^96 means raw price one
    assert univ3.sqrt_price_x96_to_price(2.0**96, 18, 18) == pytest.approx(1.0)
    # a raw price of 2000 USDC (6 decimals) per ETH (18 decimals) in token1 per token0 terms
    x96 = univ3.price_to_sqrt_price_x96(2000.0, 18, 6)
    assert x96 / 2.0**96 == pytest.approx(math.sqrt(2000.0 * 1e-12))
    assert univ3.sqrt_price_x96_to_price(x96, 18, 6) == pytest.approx(2000.0)


def test_amounts_hand_computed() -> None:
    # L = 1000, range sqrt 1..2, price sqrt 1.5
    a0, a1 = univ3.amounts_from_liquidity(1000.0, 1.5, 1.0, 2.0)
    assert a0 == pytest.approx(1000 * (1 / 1.5 - 0.5))
    assert a1 == pytest.approx(500.0)
    assert univ3.amounts_from_liquidity(1000.0, 0.5, 1.0, 2.0) == (500.0, 0.0)
    assert univ3.amounts_from_liquidity(1000.0, 3.0, 1.0, 2.0) == (0.0, 1000.0)


def test_liquidity_round_trip() -> None:
    for s in (0.9, 1.0, 1.4, 2.0, 2.5):
        a0, a1 = univ3.amounts_from_liquidity(777.0, s, 1.0, 2.0)
        assert univ3.liquidity_from_amounts(a0, a1, s, 1.0, 2.0) == pytest.approx(777.0)


def test_value_monotone_in_liquidity_and_concave_in_range() -> None:
    v1 = univ3.position_value(1.0, 1.5, 1.0, 2.0)
    v2 = univ3.position_value(2.0, 1.5, 1.0, 2.0)
    assert v2 == pytest.approx(2 * v1)
    prices = [1.0 + 0.1 * i for i in range(11)]
    vals = [univ3.position_value(1.0, math.sqrt(p), 1.0, 2.0) for p in [1.1, 1.3, 1.6, 1.9]]
    assert all(b > a for a, b in zip(vals, vals[1:], strict=False))
    assert prices[0] == 1.0


def test_swap_exact_in_both_directions_and_constant_product() -> None:
    liq, s = 1000.0, 1.0
    step = univ3.swap_exact_in(liq, s, 10.0, True, 0.003)
    net = 10.0 * 0.997
    # virtual reserves x = L/s, y = L*s must satisfy x*y = L^2 after the net input
    x_after = liq / s + net
    y_after = liq * liq / x_after
    assert liq * step.sqrt_price_next == pytest.approx(y_after)
    assert step.amount_out == pytest.approx(liq * s - y_after)
    assert step.fee_amount == pytest.approx(0.03)
    up = univ3.swap_exact_in(liq, s, 10.0, False, 0.003)
    assert up.sqrt_price_next > s > step.sqrt_price_next
    assert up.amount_out == pytest.approx(1000 * (1 - 1 / up.sqrt_price_next))


def test_swap_target_caps_input() -> None:
    step = univ3.swap_exact_in(1000.0, 1.0, 1e9, True, 0.003, sqrt_target=0.99)
    assert step.reached_target
    assert step.sqrt_price_next == 0.99
    assert step.amount_in == pytest.approx(1000 * (1 / 0.99 - 1) / 0.997)


@pytest.mark.parametrize("zero_for_one", [True, False])
def test_exact_out_inverts_exact_in(zero_for_one: bool) -> None:
    fee = 0.0005
    forward = univ3.swap_exact_in(5000.0, 1.2, 25.0, zero_for_one, fee)
    back = univ3.swap_exact_out(5000.0, 1.2, forward.amount_out, zero_for_one, fee)
    assert back.amount_in == pytest.approx(25.0)
    assert back.sqrt_price_next == pytest.approx(forward.sqrt_price_next)
    assert back.fee_amount == pytest.approx(forward.fee_amount)


def test_exact_out_too_large_raises() -> None:
    with pytest.raises(ValueError):
        univ3.swap_exact_out(10.0, 1.0, 11.0, True, 0.003)
    with pytest.raises(ValueError):
        univ3.swap_exact_out(10.0, 1.0, 11.0, False, 0.003)


def test_swap_conserves_position_value_without_fee() -> None:
    # a fee free swap leaves the pool's constant product, so value at the new price is consistent
    step = univ3.swap_exact_in(100.0, 1.0, 5.0, False, 0.0)
    a0, a1 = univ3.amounts_from_liquidity(100.0, 1.0, 0.5, 4.0)
    b0, b1 = univ3.amounts_from_liquidity(100.0, step.sqrt_price_next, 0.5, 4.0)
    assert b1 - a1 == pytest.approx(step.amount_in)
    assert a0 - b0 == pytest.approx(step.amount_out)
