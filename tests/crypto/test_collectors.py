from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from holdingsalpha.crypto.collectors import run, sources


def fake_handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "get_book_summary_by_currency" in url:
        kind = request.url.params["kind"]
        cur = request.url.params["currency"]
        row: dict[str, Any] = {"instrument_name": f"{cur}-26MAR27-80000-C", "mark_iv": 61.5, "bid_price": 0.006}
        if kind == "future":
            row = {"instrument_name": f"{cur}-PERPETUAL", "funding_8h": 4.1e-05, "mark_price": 47000.5}
        return httpx.Response(200, json={"result": [row], "usOut": 1798021284002344})
    if "get_volatility_index_data" in url:
        return httpx.Response(200, json={"result": {"data": [[1798020000000, 50.1, 51.0, 49.9, 50.5]]}})
    if "open-interest" in url:
        return httpx.Response(
            200, json={"data": [{"instId": "BTC-USDT-SWAP", "oi": "1", "oiCcy": "2", "oiUsd": "3", "ts": "4"}]}
        )
    if "mark-price" in url:
        return httpx.Response(200, json={"data": [{"instId": "BTC-USDT-SWAP", "markPx": "47000", "ts": "5"}]})
    if "funding-rate" in url:
        inst = request.url.params["instId"]
        return httpx.Response(200, json={"data": [{"instId": inst, "fundingRate": "0.0001", "fundingTime": "6"}]})
    if "hyperliquid" in url:
        body = json.loads(request.content)
        assert body == {"type": "metaAndAssetCtxs"}
        meta = {"universe": [{"name": "BTC", "maxLeverage": 40}]}
        ctxs = [{"funding": "0.0000125", "markPx": "47270.0", "impactPxs": ["47270.0", "47271.0"]}]
        return httpx.Response(200, json=[meta, ctxs])
    return httpx.Response(404)


@pytest.fixture
def client() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(fake_handler))


def test_deribit_options_tags_rows(client: httpx.Client) -> None:
    rows = sources.deribit_book_summary(client, "option")
    assert [r["instrument_name"] for r in rows] == ["BTC-26MAR27-80000-C", "ETH-26MAR27-80000-C"]
    assert all(r["source"] == "deribit" and isinstance(r["received_ms"], int) for r in rows)


def test_hyperliquid_splits_impact_prices(client: httpx.Client) -> None:
    (row,) = sources.hyperliquid_perps(client)
    assert row["name"] == "BTC"
    assert (row["impactBidPx"], row["impactAskPx"]) == ("47270.0", "47271.0")


def test_okx_joins_open_interest_and_mark(client: httpx.Client) -> None:
    rows = sources.okx_swaps(client)
    btc = next(r for r in rows if r["instId"] == "BTC-USDT-SWAP")
    assert btc["funding_fundingRate"] == "0.0001" and btc["oiUsd"] == "3" and btc["markPx"] == "47000"
    eth = next(r for r in rows if r["instId"] == "ETH-USDT-SWAP")
    assert eth["oi"] is None


def test_rows_to_frame_keeps_everything_as_text() -> None:
    frame = run.rows_to_frame([{"a": 1, "received_ms": 5}, {"a": "x", "b": [1, 2], "received_ms": 6}])
    assert frame.schema["a"] == pl.String and frame.schema["received_ms"] == pl.Int64
    assert frame["b"].to_list() == [None, "[1, 2]"]


def test_collect_writes_files_and_survives_a_failing_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_: httpx.Client) -> list[sources.Row]:
        raise RuntimeError("venue down")

    monkeypatch.setattr(run, "make_client", lambda: httpx.Client(transport=httpx.MockTransport(fake_handler)))
    monkeypatch.setitem(sources.FETCHERS, "okx_swaps", boom)
    status = run.collect(tmp_path)
    assert status["sources"]["okx_swaps"]["ok"] is False
    assert status["sources"]["deribit_options"] == {**status["sources"]["deribit_options"], "ok": True, "rows": 2}
    written = sorted(p.relative_to(tmp_path).parts[0] for p in tmp_path.rglob("*.parquet"))
    assert written == ["deribit_dvol", "deribit_futures", "deribit_options", "hyperliquid_perps"]
