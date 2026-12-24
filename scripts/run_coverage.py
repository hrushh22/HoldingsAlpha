"""Price coverage of fund equity holdings and a survivorship bound for the stock-level spreads.

python scripts/run_coverage.py --out results/coverage.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

WH = Path("data/warehouse")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cmap = (
        pl.read_parquet("data/raw/prices_hf/cusip_ticker.parquet")
        .select("cusip")
        .unique()
        .with_columns(pl.lit(True).alias("priced"))
    )
    rows = []
    for fp in sorted(WH.glob("*_positions.parquet")):
        p = pl.read_parquet(fp, columns=["cusip", "value_usd", "asset_category"]).filter(
            (pl.col("asset_category") == "EC") & (pl.col("value_usd") > 0)
        )
        p = p.join(cmap, on="cusip", how="left")
        tot = float(p["value_usd"].sum())
        ok = float(p.filter(pl.col("priced").is_not_null())["value_usd"].sum())
        names = p["cusip"].n_unique()
        okn = p.filter(pl.col("priced").is_not_null())["cusip"].n_unique()
        rows.append((fp.name.split("_")[0], ok / tot, okn / names, names))
    avg_v = sum(r[1] for r in rows) / len(rows)
    avg_n = sum(r[2] for r in rows) / len(rows)
    lines = [
        "# Price coverage of fund equity holdings",
        "",
        "Share of reported common stock value and of distinct securities that have a price history in the free",
        "per ticker price files. Securities without prices include foreign listings and delisted names.",
        "",
        "| quarter | value covered | securities covered | securities |",
        "| --- | --- | --- | --- |",
        *[f"| {q} | {v:.1%} | {n:.1%} | {c:,} |" for q, v, n, c in rows],
        "",
        f"Average coverage is {avg_v:.1%} of value and {avg_n:.1%} of securities.",
        "",
        "## Survivorship bound",
        "",
        "Delisted names are the main risk because a stock that fails drops out of the price files and out of the",
        "tests. If a share d of a leg is delisted with a return of minus 30 percent over the horizon (the",
        "Shumway convention for performance delistings) that leg is overstated by about 0.3 d. A missing failure",
        "in the short leg understates a long minus short spread and one in the long leg overstates it.",
        "A d of 1 percent moves a quarterly spread by 0.3 points. Reported spreads smaller than that should not",
        "be read as evidence either way. Coverage is also low because the price files hold mostly US listings",
        "while the funds hold many foreign shares. The stock level tests are flagged as survivor tilted.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
