"""Snapshot fetchers for free public crypto endpoints.

Each fetcher returns a list of flat row dicts. Every row carries the source, the endpoint name
and the local receive time in milliseconds (received_ms). Exchange timestamps are kept as the
venue reports them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx

from holdingsalpha.crypto.collectors.http import now_ms, request_json

Row = dict[str, Any]

DERIBIT = "https://www.deribit.com/api/v2/public"
OKX = "https://www.okx.com/api/v5/public"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"

DERIBIT_CURRENCIES = ("BTC", "ETH")
OKX_SWAPS = (
    "BTC-USDT-SWAP",
    "ETH-USDT-SWAP",
    "SOL-USDT-SWAP",
    "XRP-USDT-SWAP",
    "DOGE-USDT-SWAP",
    "BTC-USD-SWAP",
    "ETH-USD-SWAP",
)


def _tag(rows: list[Row], source: str, endpoint: str, received_ms: int) -> list[Row]:
    for row in rows:
        row["source"] = source
        row["endpoint"] = endpoint
        row["received_ms"] = received_ms
    return rows


def deribit_book_summary(client: httpx.Client, kind: str) -> list[Row]:
    """All BTC and ETH instruments of one kind (option or future) with marks, quotes and open interest."""
    rows: list[Row] = []
    for currency in DERIBIT_CURRENCIES:
        body = request_json(
            client, "GET", f"{DERIBIT}/get_book_summary_by_currency", params={"currency": currency, "kind": kind}
        )
        received = now_ms()
        result = [dict(r) for r in body["result"]]
        for r in result:
            r["deribit_us_out"] = body.get("usOut")
        rows.extend(_tag(result, "deribit", f"book_summary_{kind}", received))
    return rows


def deribit_dvol(client: httpx.Client, lookback_hours: int = 3) -> list[Row]:
    """Hourly DVOL candles for the last few hours. Overlaps between snapshots are removed downstream."""
    rows: list[Row] = []
    end = now_ms()
    start = end - lookback_hours * 3_600_000
    for currency in DERIBIT_CURRENCIES:
        body = request_json(
            client,
            "GET",
            f"{DERIBIT}/get_volatility_index_data",
            params={"currency": currency, "start_timestamp": start, "end_timestamp": end, "resolution": "3600"},
        )
        received = now_ms()
        candles = [
            {"currency": currency, "ts": c[0], "open": c[1], "high": c[2], "low": c[3], "close": c[4]}
            for c in body["result"]["data"]
        ]
        rows.extend(_tag(candles, "deribit", "dvol", received))
    return rows


def okx_swaps(client: httpx.Client) -> list[Row]:
    """Funding, open interest and mark price for a fixed set of OKX perpetual swaps."""
    oi_body = request_json(client, "GET", f"{OKX}/open-interest", params={"instType": "SWAP"})
    mark_body = request_json(client, "GET", f"{OKX}/mark-price", params={"instType": "SWAP"})
    oi = {r["instId"]: r for r in oi_body["data"]}
    mark = {r["instId"]: r for r in mark_body["data"]}
    rows: list[Row] = []
    for inst in OKX_SWAPS:
        body = request_json(client, "GET", f"{OKX}/funding-rate", params={"instId": inst})
        received = now_ms()
        for r in body["data"]:
            row = {f"funding_{k}": v for k, v in r.items()}
            row["instId"] = inst
            row["oi"] = oi.get(inst, {}).get("oi")
            row["oiCcy"] = oi.get(inst, {}).get("oiCcy")
            row["oiUsd"] = oi.get(inst, {}).get("oiUsd")
            row["oi_ts"] = oi.get(inst, {}).get("ts")
            row["markPx"] = mark.get(inst, {}).get("markPx")
            row["mark_ts"] = mark.get(inst, {}).get("ts")
            rows.extend(_tag([row], "okx", "swap", received))
    return rows


def hyperliquid_perps(client: httpx.Client) -> list[Row]:
    """Every Hyperliquid perpetual with funding, premium, open interest and prices in one call."""
    body = request_json(client, "POST", HYPERLIQUID, json_body={"type": "metaAndAssetCtxs"})
    received = now_ms()
    meta, ctxs = body
    rows: list[Row] = []
    for asset, ctx in zip(meta["universe"], ctxs, strict=True):
        row: Row = {
            "name": asset["name"],
            "maxLeverage": asset.get("maxLeverage"),
            "isDelisted": asset.get("isDelisted"),
        }
        for key, value in ctx.items():
            if key == "impactPxs":
                bid, ask = (value or [None, None])[:2]
                row["impactBidPx"], row["impactAskPx"] = bid, ask
            else:
                row[key] = value
        rows.append(row)
    return _tag(rows, "hyperliquid", "meta_and_asset_ctxs", received)


FETCHERS: dict[str, Callable[[httpx.Client], list[Row]]] = {
    "deribit_options": lambda c: deribit_book_summary(c, "option"),
    "deribit_futures": lambda c: deribit_book_summary(c, "future"),
    "deribit_dvol": deribit_dvol,
    "okx_swaps": okx_swaps,
    "hyperliquid_perps": hyperliquid_perps,
}
