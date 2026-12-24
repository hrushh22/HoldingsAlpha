"""C4 on real data: arbitrage share and realised LVR of the Uniswap v3 USDC/WETH 0.05 percent pool.

Swap logs come from a free public Ethereum RPC. The reference price is the Binance ETHUSDT spot trade
before each block. Both are free and need no key.

    python scripts/run_c4_defi.py --day 2026-11-10 --start-hour 14 --hours 6 --out results/c4_defi.md
"""

from __future__ import annotations

import argparse
import io
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

from holdingsalpha.crypto.defi import arbitrage, events
from holdingsalpha.crypto.perps import binance_files as bf

RPC = "https://ethereum-rpc.publicnode.com"
POOL = "0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640"
FEE = 0.0005
CHUNK = 400


def post(client: httpx.Client, payload: object) -> object:
    for attempt in range(8):
        r = client.post(RPC, json=payload)
        if r.status_code == 200:
            return r.json()
        time.sleep(2.0 * (attempt + 1))
    r.raise_for_status()
    return None


def rpc(client: httpx.Client, method: str, params: list) -> object:  # type: ignore[type-arg]
    body = post(client, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    if "error" in body:
        raise RuntimeError(body["error"])
    time.sleep(0.2)
    return body["result"]


def block_time(client: httpx.Client, n: int) -> int:
    b = rpc(client, "eth_getBlockByNumber", [hex(n), False])
    return int(b["timestamp"], 16)  # type: ignore[index]


def block_at(client: httpx.Client, ts: int) -> int:
    hi = int(rpc(client, "eth_blockNumber", []), 16)  # type: ignore[arg-type]
    lo = hi - 9_000
    while lo < hi:
        mid = (lo + hi) // 2
        if block_time(client, mid) < ts:
            lo = mid + 1
        else:
            hi = mid
    return lo


def fetch_logs(client: httpx.Client, a: int, b: int) -> list[dict]:  # type: ignore[type-arg]
    out: list[dict] = []  # type: ignore[type-arg]
    for lo in range(a, b, CHUNK):
        hi = min(lo + CHUNK - 1, b - 1)
        res = rpc(
            client,
            "eth_getLogs",
            [{"fromBlock": hex(lo), "toBlock": hex(hi), "address": POOL, "topics": [events.SWAP_TOPIC]}],
        )
        out.extend(res)  # type: ignore[arg-type]
    return out


def block_times(client: httpx.Client, blocks: list[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for i in range(0, len(blocks), 100):
        batch = [
            {"jsonrpc": "2.0", "id": j, "method": "eth_getBlockByNumber", "params": [hex(n), False]}
            for j, n in enumerate(blocks[i : i + 100])
        ]
        for item in post(client, batch):  # type: ignore[attr-defined,union-attr]
            out[blocks[i + item["id"]]] = int(item["result"]["timestamp"], 16)
    return out


def eth_prices(client: httpx.Client, day: str, root: Path) -> pl.DataFrame:
    url = f"{bf.BASE_URL}/data/spot/daily/aggTrades/ETHUSDT/ETHUSDT-aggTrades-{day}.zip"
    path = bf.download(url, client, root)
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    df = pl.read_csv(io.BytesIO(raw), has_header=raw[:1].isalpha(), new_columns=None)
    t = pl.col(df.columns[5]).cast(pl.Int64)
    ms = pl.when(t > 10**14).then(t // 1000).otherwise(t)
    return df.select(ms.alias("ms"), pl.col(df.columns[1]).cast(pl.Float64).alias("px")).sort("ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--day", required=True)
    ap.add_argument("--start-hour", type=int, default=14)
    ap.add_argument("--hours", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("data/crypto/binance"))
    a = ap.parse_args()
    d0 = datetime.fromisoformat(a.day).replace(tzinfo=UTC)
    t0 = int(d0.timestamp()) + a.start_hour * 3600
    t1 = t0 + a.hours * 3600
    with httpx.Client(timeout=120) as client:
        b0, b1 = block_at(client, t0), block_at(client, t1)
        logs = fetch_logs(client, b0, b1)
        blocks = sorted({int(x["blockNumber"], 16) for x in logs})
        times = block_times(client, blocks)
        px = eth_prices(client, a.day, a.root)
    rows = [
        {
            "block_timestamp": datetime.fromtimestamp(times[int(x["blockNumber"], 16)], UTC),
            "block_number": int(x["blockNumber"], 16),
            "transaction_hash": x["transactionHash"],
            "log_index": int(x["logIndex"], 16),
            "address": x["address"],
            "topics": x["topics"],
            "data": x["data"],
        }
        for x in logs
    ]
    raw = pl.DataFrame(rows, schema=events.RAW_LOG_SCHEMA)
    swaps = events.decode_swaps(raw)
    # reference: last ETHUSDT trade at or before the block time, expressed as WETH per USDC
    blk = pl.DataFrame({"block_number": blocks, "ms": [times[b] * 1000 for b in blocks]}).sort("ms")
    ref = blk.join_asof(px, on="ms").with_columns((1.0 / pl.col("px")).alias("ref_price")).drop_nulls("ref_price")
    flagged = arbitrage.flag_cex_dex_swaps(swaps, ref.select("block_number", "ref_price"), 6, 18, FEE).drop_nulls(
        "pre_price"
    )
    flagged = flagged.with_columns((pl.col("amount0").abs() / 1e6).alias("usd"))
    n = flagged.height
    arb = flagged.filter(pl.col("is_arb"))
    share = arbitrage.arb_share(flagged)
    vol = float(flagged["usd"].sum())
    vol_arb = float(arb["usd"].sum())
    # profit is in WETH (token1) at the reference price, convert to USD with the same reference
    profit_usd = float((arb["profit"] / arb["ref_price"]).sum())
    fees_usd = FEE * float(flagged.filter(pl.col("amount0") > 0)["usd"].sum()) + FEE * float(
        flagged.filter(pl.col("amount0") < 0)["usd"].sum()
    )
    fees_arb = FEE * vol_arb
    lines = [
        f"# C4: Uniswap v3 USDC/WETH 0.05 percent pool on {a.day}",
        "",
        "Swap logs from a free public Ethereum RPC for the pool 0x88e6...5640. The reference price is the last",
        "Binance ETHUSDT spot trade before each block. The window is "
        f"{a.start_hour}:00 to {a.start_hour + a.hours}:00 UTC.",
        "",
        "## Results",
        "",
        f"- Swaps in the window: {n:,} in {len(blocks):,} blocks. Volume ${vol / 1e6:,.1f} million.",
        f"- Swaps that trade toward the Binance price from outside the fee band: {share:.1%} of swaps and "
        f"{vol_arb / vol:.1%} of volume.",
        f"- Gross profit of those swaps at the Binance price: ${profit_usd:,.0f}. This is a proxy for LVR on the "
        "part of the flow that looks like arbitrage.",
        f"- Fee income on all volume at 0.05 percent: ${fees_usd:,.0f}. Fees paid by the flagged swaps: "
        f"${fees_arb:,.0f}.",
        f"- Gross arbitrage profit as a share of fees on all volume: {profit_usd / fees_usd:.1%}.",
        "",
        "## Limits",
        "",
        "- One pool and one six hour window. Not a result about DeFi in general.",
        "- The Binance price is a spot trade and the fee band uses the pool fee only. Gas and the time between",
        "  the exchange trade and the block are ignored so the flag misses some arbitrage and includes some noise.",
        "- Profit is measured against the Binance price at the block time and is before gas. Swap amounts include the",
        "  fee the swapper pays so the profit is already net of the pool fee.",
        "- Public nodes serve logs only for roughly the last day or two so the window cannot be moved far back.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    flagged.write_parquet(a.root.parent / f"c4_swaps_{a.day}.parquet")


if __name__ == "__main__":
    main()
