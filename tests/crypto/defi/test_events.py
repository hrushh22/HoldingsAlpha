from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import polars as pl
import pytest

from holdingsalpha.crypto.defi import events

_RC = [
    0x1,
    0x8082,
    0x800000000000808A,
    0x8000000080008000,
    0x808B,
    0x80000001,
    0x8000000080008081,
    0x8000000000008009,
    0x8A,
    0x88,
    0x80008009,
    0x8000000A,
    0x8000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x80000001,
    0x8000000080008008,
]
_ROT = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]]
_M = (1 << 64) - 1


def _rol(v: int, n: int) -> int:
    n %= 64
    return ((v << n) | (v >> (64 - n))) & _M if n else v


def keccak256(data: bytes) -> bytes:
    """Reference keccak used only to document and verify the topic constants."""
    rate = 136
    p = bytearray(data) + b"\x01"
    while len(p) % rate:
        p += b"\x00"
    p[-1] |= 0x80
    s = [0] * 25
    for off in range(0, len(p), rate):
        for i in range(rate // 8):
            s[i] ^= int.from_bytes(p[off + 8 * i : off + 8 * i + 8], "little")
        for rc in _RC:
            c = [s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20] for x in range(5)]
            d = [c[(x - 1) % 5] ^ _rol(c[(x + 1) % 5], 1) for x in range(5)]
            for i in range(25):
                s[i] ^= d[i % 5]
            b = [0] * 25
            for x in range(5):
                for y in range(5):
                    b[y + 5 * ((2 * x + 3 * y) % 5)] = _rol(s[x + 5 * y], _ROT[x][y])
            for x in range(5):
                for y in range(5):
                    s[x + 5 * y] = b[x + 5 * y] ^ (~b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y])
            s[0] ^= rc
    return b"".join(s[i].to_bytes(8, "little") for i in range(4))


def test_keccak_reference_empty_input() -> None:
    assert keccak256(b"").hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"


def test_topic_constants_match_signatures() -> None:
    for topic, sig in events.SIGNATURES.items():
        assert "0x" + keccak256(sig.encode()).hex() == topic


def word(value: int) -> str:
    return format(value % (1 << 256), "064x")


def addr_topic(a: int) -> str:
    return "0x" + format(a, "064x")


def int_topic(v: int) -> str:
    return "0x" + word(v)


def make_logs(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=events.RAW_LOG_SCHEMA)


def base(i: int) -> dict[str, Any]:
    return {
        "block_timestamp": datetime(2024, 1, 1, 0, 0, i, tzinfo=UTC),
        "block_number": 100 + i,
        "transaction_hash": f"0x{i:064x}",
        "log_index": i,
        "address": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640",
    }


def test_signed_decoding() -> None:
    assert events.decode_int(word(-1)) == -1
    assert events.decode_int(word(-887272)) == -887272
    assert events.decode_int(word(5)) == 5
    assert events.decode_uint(word(2**255)) == 2**255
    assert events.decode_int(word(-(2**255))) == -(2**255)


def test_decode_swap() -> None:
    sqrt_x96 = 3 * 2**96
    data = "0x" + word(-5 * 10**18) + word(10**10) + word(sqrt_x96) + word(12345678) + word(-201234)
    row = {
        **base(0),
        "topics": [events.SWAP_TOPIC, addr_topic(0xAAA), addr_topic(0xBBB)],
        "data": data,
    }
    other = {**base(1), "topics": ["0x" + "11" * 32], "data": "0x"}
    df = events.decode_swaps(make_logs([row, other]))
    assert df.height == 1
    r = df.row(0, named=True)
    assert r["amount0"] == -5e18
    assert r["amount1"] == 1e10
    assert r["sqrt_price_x96"] == float(sqrt_x96)
    assert r["liquidity"] == 12345678.0
    assert r["tick"] == -201234
    assert r["sender"] == "0x" + "0" * 37 + "aaa"
    assert r["recipient"].endswith("bbb")


def test_decode_mint_burn_collect() -> None:
    mint = {
        **base(0),
        "topics": [events.MINT_TOPIC, addr_topic(0x1), int_topic(-60), int_topic(120)],
        "data": "0x" + word(0x2) + word(1000) + word(7) + word(9),
    }
    burn = {
        **base(1),
        "topics": [events.BURN_TOPIC, addr_topic(0x1), int_topic(-60), int_topic(120)],
        "data": "0x" + word(400) + word(3) + word(4),
    }
    collect = {
        **base(2),
        "topics": [events.COLLECT_TOPIC, addr_topic(0x1), int_topic(-60), int_topic(120)],
        "data": "0x" + word(0x3) + word(11) + word(13),
    }
    logs = make_logs([mint, burn, collect])
    m = events.decode_mints(logs).row(0, named=True)
    assert (m["tick_lower"], m["tick_upper"], m["amount"], m["amount0"], m["amount1"]) == (
        -60,
        120,
        1000.0,
        7.0,
        9.0,
    )
    assert m["sender"].endswith("2")
    b = events.decode_burns(logs).row(0, named=True)
    assert (b["amount"], b["amount0"], b["amount1"]) == (400.0, 3.0, 4.0)
    c = events.decode_collects(logs).row(0, named=True)
    assert (c["amount0"], c["amount1"], c["tick_lower"]) == (11.0, 13.0, -60)
    assert c["recipient"].endswith("3")


def test_empty_result_has_schema() -> None:
    df = events.decode_swaps(make_logs([]))
    assert df.height == 0
    assert df.schema["tick"] == pl.Int32


def test_data_words_and_hex_helpers() -> None:
    assert events.data_words("0x" + word(1) + word(2)) == [word(1), word(2)]
    assert events.strip_hex("0XAB") == "ab"
    with pytest.raises(ValueError):
        events.decode_uint("0xzz")
