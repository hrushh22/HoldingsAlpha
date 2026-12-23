"""Decode Uniswap v3 pool event logs from raw BigQuery log rows.

The input frame follows the layout of bigquery-public-data.crypto_ethereum.logs
with columns block_timestamp, block_number, transaction_hash, log_index,
address, topics (list of hex strings) and data (hex string). Token amounts are
stored as Float64 in raw units so values above 2^63 do not overflow. The
helpers decode_uint and decode_int return exact Python integers.
"""

from __future__ import annotations

from typing import Any

import polars as pl

# keccak256 of the canonical event signatures.
SWAP_TOPIC = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
MINT_TOPIC = "0x7a53080ba414158be7ec69b987b5fb7d07dee101fe85488f0853ae16239d0bde"
BURN_TOPIC = "0x0c396cd989a39f4459b5fa1aed6a9a8dcdbc45908acfd67e028cd568da98982c"
COLLECT_TOPIC = "0x70935338e69775456a85ddef226c395fb668b63fa0115f5f20610b388e6ca9c0"

SIGNATURES = {
    SWAP_TOPIC: "Swap(address,address,int256,int256,uint160,uint128,int24)",
    MINT_TOPIC: "Mint(address,address,int24,int24,uint128,uint256,uint256)",
    BURN_TOPIC: "Burn(address,int24,int24,uint128,uint256,uint256)",
    COLLECT_TOPIC: "Collect(address,address,int24,int24,uint128,uint128)",
}

RAW_LOG_SCHEMA: dict[str, Any] = {
    "block_timestamp": pl.Datetime("us", "UTC"),
    "block_number": pl.Int64,
    "transaction_hash": pl.String,
    "log_index": pl.Int64,
    "address": pl.String,
    "topics": pl.List(pl.String),
    "data": pl.String,
}

_BASE_COLUMNS = ["block_timestamp", "block_number", "transaction_hash", "log_index", "address"]


def strip_hex(value: str) -> str:
    """Remove the 0x prefix and lower case a hex string."""
    return value[2:].lower() if value[:2].lower() == "0x" else value.lower()


def decode_uint(word: str) -> int:
    """Decode a hex word as an unsigned integer."""
    return int(strip_hex(word), 16)


def decode_int(word: str) -> int:
    """Decode a 32 byte hex word as a two's complement signed integer."""
    h = strip_hex(word)
    value = int(h, 16)
    bits = 4 * len(h)
    return value - (1 << bits) if value >= 1 << (bits - 1) else value


def topic_to_address(topic: str) -> str:
    """Last 20 bytes of a topic as a lower case 0x address."""
    return "0x" + strip_hex(topic)[-40:]


def data_words(data: str) -> list[str]:
    """Split event data into 32 byte hex words."""
    h = strip_hex(data)
    return [h[i : i + 64] for i in range(0, len(h), 64)]


def _base(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in _BASE_COLUMNS}


def _rows(logs: pl.DataFrame, topic0: str) -> list[dict[str, Any]]:
    sel = logs.filter(pl.col("topics").list.first() == topic0)
    return sel.to_dicts()


def _frame(rows: list[dict[str, Any]], schema: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=schema)


_SWAP_SCHEMA: dict[str, Any] = {
    **{k: RAW_LOG_SCHEMA[k] for k in _BASE_COLUMNS},
    "sender": pl.String,
    "recipient": pl.String,
    "amount0": pl.Float64,
    "amount1": pl.Float64,
    "sqrt_price_x96": pl.Float64,
    "liquidity": pl.Float64,
    "tick": pl.Int32,
}


def decode_swaps(logs: pl.DataFrame) -> pl.DataFrame:
    """Decode Swap events. Positive amounts flow into the pool."""
    out = []
    for r in _rows(logs, SWAP_TOPIC):
        w = data_words(r["data"])
        out.append(
            {
                **_base(r),
                "sender": topic_to_address(r["topics"][1]),
                "recipient": topic_to_address(r["topics"][2]),
                "amount0": float(decode_int(w[0])),
                "amount1": float(decode_int(w[1])),
                "sqrt_price_x96": float(decode_uint(w[2])),
                "liquidity": float(decode_uint(w[3])),
                "tick": decode_int(w[4]),
            }
        )
    return _frame(out, _SWAP_SCHEMA)


_MINT_SCHEMA: dict[str, Any] = {
    **{k: RAW_LOG_SCHEMA[k] for k in _BASE_COLUMNS},
    "owner": pl.String,
    "sender": pl.String,
    "tick_lower": pl.Int32,
    "tick_upper": pl.Int32,
    "amount": pl.Float64,
    "amount0": pl.Float64,
    "amount1": pl.Float64,
}


def decode_mints(logs: pl.DataFrame) -> pl.DataFrame:
    """Decode Mint events."""
    out = []
    for r in _rows(logs, MINT_TOPIC):
        w = data_words(r["data"])
        out.append(
            {
                **_base(r),
                "owner": topic_to_address(r["topics"][1]),
                "sender": topic_to_address(w[0]),
                "tick_lower": decode_int(r["topics"][2]),
                "tick_upper": decode_int(r["topics"][3]),
                "amount": float(decode_uint(w[1])),
                "amount0": float(decode_uint(w[2])),
                "amount1": float(decode_uint(w[3])),
            }
        )
    return _frame(out, _MINT_SCHEMA)


_BURN_SCHEMA: dict[str, Any] = {
    **{k: RAW_LOG_SCHEMA[k] for k in _BASE_COLUMNS},
    "owner": pl.String,
    "tick_lower": pl.Int32,
    "tick_upper": pl.Int32,
    "amount": pl.Float64,
    "amount0": pl.Float64,
    "amount1": pl.Float64,
}


def decode_burns(logs: pl.DataFrame) -> pl.DataFrame:
    """Decode Burn events."""
    out = []
    for r in _rows(logs, BURN_TOPIC):
        w = data_words(r["data"])
        out.append(
            {
                **_base(r),
                "owner": topic_to_address(r["topics"][1]),
                "tick_lower": decode_int(r["topics"][2]),
                "tick_upper": decode_int(r["topics"][3]),
                "amount": float(decode_uint(w[0])),
                "amount0": float(decode_uint(w[1])),
                "amount1": float(decode_uint(w[2])),
            }
        )
    return _frame(out, _BURN_SCHEMA)


_COLLECT_SCHEMA: dict[str, Any] = {
    **{k: RAW_LOG_SCHEMA[k] for k in _BASE_COLUMNS},
    "owner": pl.String,
    "recipient": pl.String,
    "tick_lower": pl.Int32,
    "tick_upper": pl.Int32,
    "amount0": pl.Float64,
    "amount1": pl.Float64,
}


def decode_collects(logs: pl.DataFrame) -> pl.DataFrame:
    """Decode Collect events."""
    out = []
    for r in _rows(logs, COLLECT_TOPIC):
        w = data_words(r["data"])
        out.append(
            {
                **_base(r),
                "owner": topic_to_address(r["topics"][1]),
                "recipient": topic_to_address(w[0]),
                "tick_lower": decode_int(r["topics"][2]),
                "tick_upper": decode_int(r["topics"][3]),
                "amount0": float(decode_uint(w[1])),
                "amount1": float(decode_uint(w[2])),
            }
        )
    return _frame(out, _COLLECT_SCHEMA)
