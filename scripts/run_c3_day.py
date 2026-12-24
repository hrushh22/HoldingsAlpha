"""C3 on one day of Binance trades: perpetual versus spot lead-lag and a Hawkes fit of order flow.

python scripts/run_c3_day.py --day 2026-11-10 --out results/c3_microstructure.md
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from holdingsalpha.crypto.micro import hawkes
from holdingsalpha.crypto.micro.leadlag import lead_lag
from holdingsalpha.crypto.perps import binance_files as bf

NAMES = ["agg_id", "price", "qty", "first_id", "last_id", "time", "buyer_maker", "best_match"]


def url(market: str, day: str) -> str:
    root = "data/spot" if market == "spot" else "data/futures/um"
    return f"{bf.BASE_URL}/{root}/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{day}.zip"


def read_trades(path: Path) -> pl.DataFrame:
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    head = raw[:1].isalpha()
    df = pl.read_csv(io.BytesIO(raw), has_header=head, new_columns=None if head else NAMES)
    df = df.rename(dict(zip(df.columns, NAMES, strict=False)))
    t = pl.col("time").cast(pl.Int64)
    ms = pl.when(t > 10**14).then(t // 1000).otherwise(t)  # microsecond stamps from 2025
    return df.select(
        ms.alias("ms"), pl.col("price").cast(pl.Float64), pl.col("buyer_maker").cast(pl.String).str.to_lowercase()
    )


def window(df: pl.DataFrame, start_hour: float, minutes: float) -> pl.DataFrame:
    day0 = int(df["ms"].min() // 86_400_000 * 86_400_000)
    lo = day0 + int(start_hour * 3_600_000)
    return df.filter((pl.col("ms") >= lo) & (pl.col("ms") < lo + int(minutes * 60_000))).sort("ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--day", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("data/crypto/binance"))
    a = ap.parse_args()
    with httpx.Client(timeout=120) as client:
        paths = {m: bf.download(url(m, a.day), client, a.root) for m in ("spot", "futures")}
    spot = window(read_trades(paths["spot"]), 14.0, 30.0)
    perp = window(read_trades(paths["futures"]), 14.0, 30.0)
    t0 = float(min(spot["ms"].min(), perp["ms"].min()))  # type: ignore[type-var]

    def series(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        d = df.group_by("ms", maintain_order=True).agg(pl.col("price").last())
        return (d["ms"].to_numpy() - t0) / 1000.0, np.log(d["price"].to_numpy())

    ts, xs = series(spot)
    tp, xp = series(perp)
    lags = np.arange(-0.5, 0.5001, 0.05)
    res = lead_lag(ts, xs, tp, xp, lags)
    # Hawkes on the first two minutes of perpetual market orders, marks 0 buy aggressor and 1 sell aggressor
    ten = perp.filter(pl.col("ms") < t0 + 120_000)
    times = (ten["ms"].to_numpy() - t0) / 1000.0 + np.arange(ten.height) * 1e-6
    marks = (ten["buyer_maker"].to_numpy() == "true").astype(np.int64)
    horizon = float(times.max()) + 1e-3
    params = hawkes.fit(times, marks, horizon, 2)
    rho = hawkes.branching_ratio(params.alpha)
    resid = hawkes.time_rescaled_residuals(params, times, marks, horizon)
    ks = [hawkes.ks_goodness_of_fit(r) for r in resid if len(r) > 10]
    lines = [
        f"# C3: BTCUSDT microstructure on {a.day}",
        "",
        "Trades from data.binance.vision, each file checked against its published checksum. The window is 14:00 to",
        "14:30 UTC for lead-lag and the first two minutes of it for the Hawkes fit.",
        "",
        "## Perpetual and spot lead-lag",
        "",
        f"Trades in the window: spot {len(ts):,} and perpetual {len(tp):,} distinct timestamps.",
        "Hayashi-Yoshida correlation of log price changes with the perpetual shifted by each lag between minus",
        "and plus half a second. A positive lag means the perpetual follows spot.",
        "",
        f"Correlation is highest at a lag of {res.best_lag * 1000:+.0f} ms. The ratio of squared correlation at",
        f"positive to negative lags is {res.ratio:.2f}. A ratio above one means spot leads the perpetual.",
        "",
        "## Order flow clustering",
        "",
        f"Bivariate Hawkes fit on {len(times):,} perpetual market orders. Branching ratio {rho:.2f}, which is the",
        "share of orders triggered by earlier orders. Time rescaling KS statistics by mark: "
        + ", ".join(f"{s:.3f} (p {p:.3f})" for s, p in ks)
        + ".",
        "",
        "## Reading",
        "",
        "- One day and one window show the tooling. They are not a result about the market in general.",
        "- A small KS p value means the exponential kernel does not fully describe the flow.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
