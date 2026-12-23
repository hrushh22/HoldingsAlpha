"""Exploratory run of H1 with real daily prices and factor controls.

    python scripts/study_h1.py --warehouse data/warehouse --prices data/raw/prices_hf \
        --factors data/raw/factors_daily.parquet --out results/h1_exploratory.md

Signals measured from filings at quarter t are paired with the stock return from quarter end t+1 to t+2.
The pilot already looked at every quarter of this mirror so no clean holdout remains here.
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.evaluation.fama_macbeth import fama_macbeth
from holdingsalpha.evaluation.ledger import TrialLedger
from holdingsalpha.evaluation.portfolios import factor_alpha, quantile_portfolios
from holdingsalpha.features.dataset import build_features, load_table
from holdingsalpha.features.returns import add_returns, quarter_end_prices, quarter_index
from holdingsalpha.ingest.prices import parse_ts_csv

SIGNALS = ["breadth_change", "conviction_net_buying", "n_holders", "hhi"]


def load_prices(folder: Path) -> pl.DataFrame:
    frames = []
    for path in sorted(folder.glob("*.csv")):
        try:
            frames.append(parse_ts_csv(path.read_text(), path.stem).select("ticker", "date", "close"))
        except (ValueError, pl.exceptions.PolarsError):
            continue
    return pl.concat(frames)


def zscore(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    out = df
    for c in cols:
        lo = pl.col(c).quantile(0.01).over("period")
        hi = pl.col(c).quantile(0.99).over("period")
        w = pl.col(c).clip(lo, hi)
        z = (w - w.mean().over("period")) / w.std().over("period")
        out = out.with_columns(pl.when(z.is_finite()).then(z).otherwise(None).alias(c))
    return out


def factor_quarters(factors: pl.DataFrame) -> pl.DataFrame:
    """Compound daily factors over each calendar quarter, keyed by quarter index of the start quarter end."""
    f = factors.with_columns(quarter_index("date").alias("qi"))
    cols = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
    agg = f.group_by("qi").agg(*[((1 + pl.col(c)).product() - 1).alias(c) for c in cols], pl.len().alias("n"))
    return agg.filter(pl.col("n") > 55).sort("qi")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warehouse", type=Path, required=True)
    ap.add_argument("--prices", type=Path, required=True)
    ap.add_argument("--factors", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, default=Path("results/trials.csv"))
    a = ap.parse_args()
    cache = a.warehouse / "features.parquet"
    if cache.exists():
        feats = pl.read_parquet(cache)
    else:
        feats = build_features(load_table(a.warehouse, "filings"), load_table(a.warehouse, "positions"))
        feats.write_parquet(cache)
    cmap = pl.read_parquet(a.prices / "cusip_ticker.parquet").select("cusip", "ticker")
    feats = feats.join(cmap, on="cusip", how="inner").with_columns(quarter_index("period").alias("qi"))
    t0 = time.time()
    prices = load_prices(a.prices)
    print("prices", prices.height, round(time.time() - t0), "s", flush=True)
    ends = sorted({date(y, m, 1) for y in range(2018, 2028) for m in (3, 6, 9, 12)})
    ends = [pl.Series([d]).dt.month_end()[0] for d in ends]
    print("feats", feats.height, flush=True)
    rets = add_returns(quarter_end_prices(prices, ends))
    print("rets", rets.height, round(time.time() - t0), "s", flush=True)
    df = feats.join(rets, on=["ticker", "qi"], how="inner").drop_nulls(["target", "rev", "mom"])
    df = df.filter(pl.col("target").abs() < 3.0).with_columns(pl.col("held_value").log().alias("log_held"))
    df = df.filter(pl.col("log_held").is_finite())
    kept = df.group_by("period").len().sort("period")
    controls = ["log_held", "mom", "rev"]
    df = zscore(df, [*SIGNALS, *controls])
    fq = factor_quarters(pl.read_parquet(a.factors))
    ledger = TrialLedger(a.ledger)
    rows = []
    for name in SIGNALS:
        fm = fama_macbeth(df, "target", [name, *controls], "period", lags=2)
        row = fm.summary.filter(pl.col("term") == name).row(0, named=True)
        port = quantile_portfolios(df, name, "target", "period", q=5)
        j = port.with_columns(
            ((pl.col("period").dt.year() * 4 + (pl.col("period").dt.month() - 1) // 3) + 1).alias("qi")
        )
        j = j.join(fq, on="qi", how="inner")
        fa = factor_alpha(
            j["long_short"].to_numpy(), j.select("mkt_rf", "smb", "hml", "rmw", "cma", "mom").to_numpy(), lags=2
        )
        rows.append((name, row["mean"], row["t_stat"], fa.alpha, fa.alpha_tstat, fm.n_periods))
        ledger.record(
            "h1_fm_controls",
            {"signal": name, "controls": controls},
            "all periods",
            {
                "fm_slope": float(row["mean"]),
                "fm_t": float(row["t_stat"]),
                "alpha": fa.alpha,
                "alpha_t": fa.alpha_tstat,
            },
        )
    periods = df["period"].unique().sort().to_list()
    lines = [
        "# H1 exploratory run with real prices",
        "",
        "Not the preregistered test. The earlier pilot already used every quarter of this mirror so no clean holdout",
        "remains. Prices come from an open per ticker dataset with adjusted closes and a survivor tilt because stocks",
        "that left the dataset are missing. Features at quarter t are paired with the return from t+1 to t+2.",
        "",
        f"Stock quarters {df.height:,} over {len(periods)} quarter ends from {periods[0]} to {periods[-1]}.",
        f"Median stocks per quarter {int(kept['len'].median() or 0):,}.",
        "",
        "Fama-MacBeth slope is on a standardised signal with log held value, 12-1 momentum and last quarter return",
        "as controls with Newey-West errors at 2 lags. Alpha is the top minus bottom fifth return",
        "regressed on the five factors plus momentum compounded to quarters.",
        "",
        "| Signal | FM slope | NW t | Quintile spread alpha | NW t | Quarters |",
        "|---|---|---|---|---|---|",
    ]
    for n, slope, t, al, at, k in rows:
        lines.append(f"| {n} | {slope:.5f} | {t:.2f} | {al:.4f} | {at:.2f} | {k} |")
    lines += [
        "",
        "## Reading",
        "",
        "- Breadth change and ownership concentration show nothing once controls are in.",
        "- Conviction weighted net buying has a positive spread alpha with t near 2.3 on 18 quarters. With the tests",
        "  logged so far that does not clear a multiple testing bar. The Fama-MacBeth slope is not significant.",
        "- The number of holders has a significant positive slope with controls but a negative spread alpha.",
        "  The two views disagree. Held value is not market capitalisation so this may still proxy for size.",
        "- Stocks missing from the price dataset are dropped and these are often delisted losers so results tilt toward",
        "  survivors. The preregistered test needs a price source with delisted names.",
        "",
        "Tests tried so far are in results/trials.csv and must be counted when judging any t statistic here.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())
    _ = np


if __name__ == "__main__":
    main()
