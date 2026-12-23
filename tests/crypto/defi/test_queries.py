from __future__ import annotations

from datetime import date

import pytest

from holdingsalpha.crypto.defi import events, queries

POOL = "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640"


def test_pool_query_contents() -> None:
    sql = queries.build_pool_events_query(POOL, date(2024, 1, 1), date(2024, 1, 8), (1, 2))
    assert "bigquery-public-data.crypto_ethereum.logs" in sql
    assert "block_timestamp >= TIMESTAMP('2024-01-01')" in sql
    assert "block_timestamp < TIMESTAMP('2024-01-08')" in sql
    assert f"address = '{POOL}'" in sql
    for t in (events.SWAP_TOPIC, events.MINT_TOPIC, events.BURN_TOPIC, events.COLLECT_TOPIC):
        assert t in sql
    assert "block_number BETWEEN 1 AND 2" in sql


def test_validation() -> None:
    with pytest.raises(ValueError):
        queries.build_pool_events_query("0x123", date(2024, 1, 1), date(2024, 1, 2))
    with pytest.raises(ValueError):
        queries.build_pool_events_query(POOL, date(2024, 1, 2), date(2024, 1, 1))
    with pytest.raises(ValueError):
        queries.build_logs_query(POOL, ("x' OR 1=1",), date(2024, 1, 1), date(2024, 1, 2))


def test_estimate_and_warning() -> None:
    est = queries.estimate_scanned_bytes(date(2024, 1, 1), date(2024, 1, 11), bytes_per_day=1e9)
    assert est == 1e10
    assert queries.scan_warning(est) is None
    msg = queries.scan_warning(5e11)
    assert msg is not None and "dry run" in msg
