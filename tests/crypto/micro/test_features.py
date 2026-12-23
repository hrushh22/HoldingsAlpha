from __future__ import annotations

import numpy as np

from holdingsalpha.crypto.micro.features import (
    effective_spread,
    microprice,
    order_flow_imbalance,
    queue_imbalance,
    realized_spread,
    signed_trade_volume,
    tick_rule_signs,
)


def a(*x: float) -> np.ndarray:
    return np.array(x, dtype=np.float64)


def test_ofi_hand_cases() -> None:
    # bid price up: +new bid size. ask unchanged: -(old - old) handled by the rule
    e = order_flow_imbalance(a(100, 101), a(5, 7), a(102, 102), a(4, 4))
    assert e[0] == 7 - 0 - (4 - 4)
    # bid price down: -old bid size. ask price down: -new ask size
    e = order_flow_imbalance(a(100, 99), a(5, 7), a(102, 101), a(4, 6))
    assert e[0] == -5 - 6
    # same prices: change in sizes on each side
    e = order_flow_imbalance(a(100, 100), a(5, 8), a(102, 102), a(4, 1))
    assert e[0] == (8 - 5) - (1 - 4)
    # ask price up: +old ask size removed from the ask side contributes positively
    e = order_flow_imbalance(a(100, 100), a(5, 5), a(102, 103), a(4, 9))
    assert e[0] == 0 + 4


def test_queue_imbalance_and_microprice() -> None:
    assert np.allclose(queue_imbalance(a(3, 0, 1), a(1, 0, 3)), [0.5, 0.0, -0.5])
    mp = microprice(a(100.0), a(9.0), a(101.0), a(1.0))
    assert np.isclose(mp[0], (101.0 * 9 + 100.0 * 1) / 10)  # heavy bid pulls toward the ask
    sym = microprice(a(100.0), a(2.0), a(101.0), a(2.0))
    assert np.isclose(sym[0], 100.5)


def test_signs_and_volume() -> None:
    s = tick_rule_signs(a(10, 11, 11, 10, 10))
    assert np.allclose(s, [1, 1, 1, -1, -1])
    assert np.allclose(signed_trade_volume(a(2, 3), a(1, -1)), [2, -3])


def test_spreads() -> None:
    price, mid, later = a(100.5, 99.5), a(100.0, 100.0), a(100.2, 99.8)
    sign = a(1, -1)
    assert np.allclose(effective_spread(price, sign, mid), [0.01, 0.01])
    assert np.allclose(realized_spread(price, sign, mid, later), [2 * 0.3 / 100, 2 * 0.3 / 100])
