from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import polars as pl
import pytest

from holdingsalpha.crypto.defi.events import RAW_LOG_SCHEMA
from holdingsalpha.crypto.flows import stablecoins as sc


def word(v: int) -> str:
    return format(v, "064x")


def row(day: int, i: int, addr: str, topics: list[str], data: str) -> dict[str, Any]:
    return {
        "block_timestamp": datetime(2024, 3, day, 12, 0, i, tzinfo=UTC),
        "block_number": 1000 + i,
        "transaction_hash": f"0x{i:064x}",
        "log_index": i,
        "address": addr,
        "topics": topics,
        "data": data,
    }


def frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=RAW_LOG_SCHEMA)


def topic(address: str) -> str:
    return "0x" + address[2:].rjust(64, "0")


def transfer(day: int, i: int, src: str, dst: str, amount: int, addr: str = sc.USDC_ADDRESS) -> dict[str, Any]:
    return row(day, i, addr, [sc.TRANSFER_TOPIC, topic(src), topic(dst)], "0x" + word(amount))


USER = "0x" + "ab" * 20


def test_usdc_mint_burn_daily() -> None:
    logs = frame(
        [
            transfer(1, 0, sc.ZERO_ADDRESS, USER, 5_000_000_000),
            transfer(1, 1, sc.ZERO_ADDRESS, USER, 1_000_000),
            transfer(1, 2, USER, sc.ZERO_ADDRESS, 2_000_000_000),
            transfer(1, 3, USER, USER, 9_000_000_000),  # ordinary transfer ignored
            transfer(2, 4, USER, sc.ZERO_ADDRESS, 3_000_000),
            transfer(2, 5, sc.ZERO_ADDRESS, USER, 7_000_000, addr="0x" + "99" * 20),  # other token
        ]
    )
    d = sc.daily_issuance(logs, "usdc")
    assert d["date"].to_list() == [date(2024, 3, 1), date(2024, 3, 2)]
    assert d["mint"].to_list() == [5001.0, 0.0]
    assert d["burn"].to_list() == [2000.0, 3.0]
    assert d["net"].to_list() == [3001.0, -3.0]


def test_usdt_issue_redeem() -> None:
    logs = frame(
        [
            row(1, 0, sc.USDT_ADDRESS, [sc.USDT_ISSUE_TOPIC], "0x" + word(1_000_000_000)),
            row(1, 1, sc.USDT_ADDRESS, [sc.USDT_REDEEM_TOPIC], "0x" + word(400_000_000)),
            row(2, 2, sc.USDT_ADDRESS, [sc.USDT_ISSUE_TOPIC], "0x" + word(5_000_000)),
        ]
    )
    d = sc.daily_issuance(logs, "USDT")
    assert d["mint"].to_list() == [1000.0, 5.0]
    assert d["burn"].to_list() == [400.0, 0.0]
    assert d["net"].to_list() == [600.0, 5.0]


def test_net_issuance_combined() -> None:
    usdc = frame([transfer(1, 0, sc.ZERO_ADDRESS, USER, 10_000_000)])
    usdt = frame([row(2, 1, sc.USDT_ADDRESS, [sc.USDT_REDEEM_TOPIC], "0x" + word(4_000_000))])
    out = sc.net_issuance({"USDC": usdc, "USDT": usdt})
    assert out["total"].to_list() == [10.0, -4.0]
    assert out["cumulative"].to_list() == [10.0, 6.0]


def test_unknown_token_and_constants() -> None:
    with pytest.raises(ValueError):
        sc.daily_issuance(frame([]), "dai")
    assert sc.USDT_ADDRESS.lower() == sc.USDT_ADDRESS and len(sc.USDT_ADDRESS) == 42
    assert len(sc.USDC_ADDRESS) == 42


def test_issuance_queries() -> None:
    q = sc.build_issuance_query("USDC", date(2024, 1, 1), date(2024, 1, 3))
    assert sc.USDC_ADDRESS in q and sc.ZERO_TOPIC in q and "block_timestamp >=" in q
    q2 = sc.build_issuance_query("USDT", date(2024, 1, 1), date(2024, 1, 3))
    assert sc.USDT_ISSUE_TOPIC in q2 and sc.USDT_REDEEM_TOPIC in q2
