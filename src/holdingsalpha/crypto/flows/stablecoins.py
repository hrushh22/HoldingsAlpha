"""Daily stablecoin mint and burn on Ethereum from raw event logs.

USDC emits ERC-20 Transfer events from the zero address on mint and to the zero
address on burn. USDT is a legacy contract that creates and destroys supply
with Issue and Redeem events that carry only an amount. Both are supported.
Contract addresses are those listed by the issuers (Circle and Tether) and on
Etherscan. Both tokens use 6 decimals.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from holdingsalpha.crypto.defi.events import (
    RAW_LOG_SCHEMA,
    data_words,
    decode_uint,
    strip_hex,
    topic_to_address,
)
from holdingsalpha.crypto.defi.queries import build_logs_query

TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
USDT_ISSUE_TOPIC = "0xcb8241adb0c3fdb35b70c24ce35c5eb0c17af7431c99f827d44a445ca624176a"
USDT_REDEEM_TOPIC = "0x702d5967f45f6513a38ffc42d6ba9bf230bd40e8f53b16363c7eb4fd2deb9a44"

USDT_ADDRESS = "0xdac17f958d2ee523a2206206994597c13d831ec7"
USDC_ADDRESS = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
ZERO_ADDRESS = "0x" + "0" * 40
ZERO_TOPIC = "0x" + "0" * 64
DECIMALS = 6


def decode_transfers(logs: pl.DataFrame) -> pl.DataFrame:
    """Decode ERC-20 Transfer logs into from, to and raw value."""
    rows: list[dict[str, Any]] = []
    for r in logs.filter(pl.col("topics").list.first() == TRANSFER_TOPIC).to_dicts():
        if len(r["topics"]) < 3:
            continue  # ERC-721 style transfers index the token id
        rows.append(
            {
                "block_timestamp": r["block_timestamp"],
                "address": r["address"].lower(),
                "sender": topic_to_address(r["topics"][1]),
                "recipient": topic_to_address(r["topics"][2]),
                "value": float(decode_uint(data_words(r["data"])[0])),
            }
        )
    schema: dict[str, Any] = {
        "block_timestamp": RAW_LOG_SCHEMA["block_timestamp"],
        "address": pl.String,
        "sender": pl.String,
        "recipient": pl.String,
        "value": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def decode_issue_redeem(logs: pl.DataFrame) -> pl.DataFrame:
    """Decode USDT Issue and Redeem logs into a signed amount (issue positive)."""
    rows: list[dict[str, Any]] = []
    sel = logs.filter(pl.col("topics").list.first().is_in([USDT_ISSUE_TOPIC, USDT_REDEEM_TOPIC]))
    for r in sel.to_dicts():
        sign = 1.0 if r["topics"][0] == USDT_ISSUE_TOPIC else -1.0
        rows.append(
            {
                "block_timestamp": r["block_timestamp"],
                "address": r["address"].lower(),
                "value": sign * float(decode_uint(strip_hex(r["data"])[:64])),
            }
        )
    schema: dict[str, Any] = {
        "block_timestamp": RAW_LOG_SCHEMA["block_timestamp"],
        "address": pl.String,
        "value": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def _daily(frame: pl.DataFrame, mint: pl.Expr, burn: pl.Expr) -> pl.DataFrame:
    return (
        frame.with_columns(pl.col("block_timestamp").dt.date().alias("date"))
        .group_by("date")
        .agg(mint.sum().alias("mint"), burn.sum().alias("burn"))
        .with_columns((pl.col("mint") - pl.col("burn")).alias("net"))
        .sort("date")
    )


def daily_issuance(logs: pl.DataFrame, token: str) -> pl.DataFrame:
    """Daily mint, burn and net issuance in whole tokens for USDT or USDC.

    Columns are date, mint, burn (positive) and net = mint - burn. Logs from
    other contracts are ignored.
    """
    scale = 10.0**DECIMALS
    name = token.upper()
    if name == "USDC":
        t = decode_transfers(logs).filter(pl.col("address") == USDC_ADDRESS)
        mint = pl.when(pl.col("sender") == ZERO_ADDRESS).then(pl.col("value")).otherwise(0.0) / scale
        burn = pl.when(pl.col("recipient") == ZERO_ADDRESS).then(pl.col("value")).otherwise(0.0) / scale
        return _daily(t, mint, burn)
    if name == "USDT":
        ir = decode_issue_redeem(logs).filter(pl.col("address") == USDT_ADDRESS)
        mint = pl.when(pl.col("value") > 0).then(pl.col("value")).otherwise(0.0) / scale
        burn = pl.when(pl.col("value") < 0).then(-pl.col("value")).otherwise(0.0) / scale
        return _daily(ir, mint, burn)
    raise ValueError("token must be USDT or USDC")


def net_issuance(logs_by_token: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Daily net issuance per token plus the combined series and its running sum."""
    parts = [
        daily_issuance(logs, tok).select("date", pl.col("net").alias(tok.lower()))
        for tok, logs in logs_by_token.items()
    ]
    out = parts[0]
    for p in parts[1:]:
        out = out.join(p, on="date", how="full", coalesce=True)
    cols = [t.lower() for t in logs_by_token]
    out = out.sort("date").fill_null(0.0)
    return out.with_columns(pl.sum_horizontal(cols).alias("total")).with_columns(
        pl.col("total").cum_sum().alias("cumulative")
    )


def build_issuance_query(token: str, start: date, end: date) -> str:
    """SQL text for the logs needed by daily_issuance. Run a dry run first."""
    name = token.upper()
    if name == "USDC":
        return build_logs_query(
            USDC_ADDRESS,
            (TRANSFER_TOPIC,),
            start,
            end,
            extra_conditions=(f"topics[SAFE_OFFSET(1)] = '{ZERO_TOPIC}' OR topics[SAFE_OFFSET(2)] = '{ZERO_TOPIC}'",),
        )
    if name == "USDT":
        return build_logs_query(USDT_ADDRESS, (USDT_ISSUE_TOPIC, USDT_REDEEM_TOPIC), start, end)
    raise ValueError("token must be USDT or USDC")
