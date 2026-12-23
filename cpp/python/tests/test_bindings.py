from __future__ import annotations

import pytest
from holdingsalpha_book import (
    ApplyResult,
    L2Book,
    OrderBook,
    Side,
    order_flow_imbalance,
)


def make_book() -> OrderBook:
    return OrderBook(0, 1000, 16)


def test_resting_and_crossing() -> None:
    book = make_book()
    assert book.add_limit(1, Side.SELL, 100, 10) == []
    assert book.best_ask.price == 100
    fills = book.add_limit(2, Side.BUY, 101, 4)
    assert len(fills) == 1
    fill = fills[0]
    assert (fill.maker_id, fill.taker_id, fill.price, fill.qty) == (1, 2, 100, 4)
    assert book.best_ask.qty == 6
    assert book.best_bid is None


def test_market_cancel_and_membership() -> None:
    book = make_book()
    book.add_limit(1, Side.BUY, 100, 5)
    book.add_limit(2, Side.BUY, 99, 5)
    assert 1 in book
    assert len(book) == 2
    assert book.cancel(1) is True
    assert book.cancel(1) is False
    fills = book.market(3, Side.SELL, 8)
    assert [(f.maker_id, f.qty) for f in fills] == [(2, 5)]
    assert len(book) == 0


def test_modify_priority_rules() -> None:
    book = make_book()
    book.add_limit(1, Side.SELL, 100, 10)
    book.add_limit(2, Side.SELL, 100, 10)
    book.modify(1, 100, 5)
    assert book.market(3, Side.BUY, 1)[0].maker_id == 1
    book.modify(1, 100, 9)
    assert book.market(4, Side.BUY, 1)[0].maker_id == 2


def test_quote_properties() -> None:
    book = make_book()
    book.add_limit(1, Side.BUY, 100, 9)
    book.add_limit(2, Side.SELL, 102, 1)
    assert book.spread == 2
    assert book.mid == 101.0
    assert book.microprice == pytest.approx((100 * 1 + 102 * 9) / 10)
    depth = book.depth(Side.BUY, 3)
    assert [(lv.price, lv.qty) for lv in depth] == [(100, 9)]
    assert book.volume_at(Side.SELL, 102) == 1


def test_errors_map_to_python_exceptions() -> None:
    book = make_book()
    book.add_limit(1, Side.BUY, 100, 1)
    with pytest.raises(ValueError):
        book.add_limit(1, Side.BUY, 99, 1)
    with pytest.raises(ValueError):
        book.add_limit(2, Side.BUY, 99, 0)
    with pytest.raises(IndexError):
        book.add_limit(2, Side.BUY, 5000, 1)
    with pytest.raises(IndexError):
        book.modify(77, 100, 1)


def test_l2_snapshot_delta_and_gap() -> None:
    book = L2Book()
    assert book.needs_resync
    assert book.apply_delta(1, [], []) == ApplyResult.NEEDS_RESYNC
    book.apply_snapshot(100, [(99, 5), (98, 7)], [(101, 4)])
    assert not book.needs_resync
    assert book.apply_delta(101, [(99, 0)], [(101, 6)]) == ApplyResult.APPLIED
    assert book.best_bid.price == 98
    assert book.best_ask.qty == 6
    assert book.apply_delta(101, [], []) == ApplyResult.STALE
    assert book.apply_delta(110, [], []) == ApplyResult.GAP
    assert book.needs_resync
    book.apply_snapshot(200, [(50, 1)], [(60, 1)])
    assert book.apply_delta_range(190, 205, [], [(60, 2)]) == ApplyResult.APPLIED
    assert book.last_sequence == 205
    assert book.level_count(Side.BUY) == 1


def test_order_flow_imbalance_between_states() -> None:
    before = OrderBook(0, 1000)
    after = OrderBook(0, 1000)
    before.add_limit(1, Side.BUY, 100, 5)
    before.add_limit(2, Side.SELL, 101, 4)
    after.add_limit(1, Side.BUY, 100, 8)
    after.add_limit(2, Side.SELL, 101, 4)
    assert order_flow_imbalance(before.top_of_book(), after.top_of_book()) == 3
