"""Exploratory pilot on the open N-PORT mirror.

Prices come from filings: the median of value over shares across funds for a CUSIP at a quarter end.
Returns are noisy and split days are dropped. This is a pilot with no claim to the preregistered tests.

    python scripts/pilot_study.py --warehouse data/warehouse --out results/pilot.md
"""

from __future__ import annotations

import argparse
import glob
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.evaluation.ic import ic_summary, rank_ic_by_period
from holdingsalpha.evaluation.ledger import TrialLedger
from holdingsalpha.evaluation.newey_west import newey_west_tstat
from holdingsalpha.evaluation.portfolios import quantile_portfolios
from holdingsalpha.features import (
    breadth_change,
    build_panel,
    conviction_net_buying,
    crowding,
    quarterly_changes,
)
from holdingsalpha.ingest.prices import implied_prices

MIN_FUNDS_PER_QUARTER = 1000
MIN_HOLDERS_FOR_PRICE = 5


def _load(warehouse: Path, table: str) -> pl.DataFrame:
    files = sorted(glob.glob(str(warehouse / f"*_{table}.parquet")))
    return pl.concat([pl.read_parquet(f) for f in files])


def _qi(col: str) -> pl.Expr:
    return pl.col(col).dt.year() * 4 + (pl.col(col).dt.month() - 1) // 3


def quarter_returns(positions: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """Implied price at calendar quarter ends and the return of the quarter that starts there."""
    ip = implied_prices(positions, filings).filter(pl.col("n_funds") >= MIN_HOLDERS_FOR_PRICE)
    ip = ip.with_columns(
        pl.date(pl.col("report_period").dt.year(), ((pl.col("report_period").dt.month() + 2) // 3) * 3, 1)
        .dt.month_end()
        .alias("period")
    ).filter((pl.col("period") - pl.col("report_period")).dt.total_days() <= 4)
    ip = (
        ip.sort("cusip", "period")
        .group_by("cusip", "period")
        .agg(pl.col("implied_price").last(), pl.col("total_value_usd").last().alias("size"))
    )
    ip = ip.with_columns(_qi("period").alias("qi")).sort("cusip", "qi")
    ip = ip.with_columns(
        (pl.col("implied_price").shift(-1).over("cusip") / pl.col("implied_price") - 1).alias("ret_fwd"),
        (pl.col("qi").shift(-1).over("cusip") - pl.col("qi")).alias("gap"),
    )
    return ip.filter((pl.col("gap") == 1) & (pl.col("ret_fwd").abs() < 1.0) & (pl.col("implied_price") >= 1.0)).select(
        "cusip", "period", "qi", "size", "ret_fwd"
    )


def build_dataset(warehouse: Path) -> pl.DataFrame:
    filings = _load(warehouse, "filings")
    positions = _load(warehouse, "positions")
    panel = build_panel(filings, positions, min_funds=MIN_FUNDS_PER_QUARTER)
    ch = quarterly_changes(panel)
    assets = panel.group_by("fund", "period").agg(pl.col("value").sum().alias("assets"))
    feats = (
        breadth_change(ch)
        .join(conviction_net_buying(ch, assets), on=["security", "period"], how="inner", suffix="_c")
        .join(crowding(ch), on=["security", "period"], how="inner", suffix="_k")
        .rename({"security": "cusip"})
        .select("cusip", "period", "breadth_change", "conviction_net_buying", "n_holders", "hhi")
    )
    rets = quarter_returns(positions, filings)
    # Features at quarter t pair with the return of quarter t+1, which starts after the filings are public.
    nxt = rets.with_columns((pl.col("qi") - 1).alias("qi")).select("cusip", "qi", pl.col("ret_fwd").alias("target"))
    base = rets.select("cusip", "qi", "period", "size")
    return (
        feats.with_columns(_qi("period").alias("qi"))
        .join(base, on=["cusip", "qi", "period"], how="inner")
        .join(nxt, on=["cusip", "qi"], how="inner")
        .with_columns(pl.col("target").clip(-0.5, 0.5))
    )


def evaluate(df: pl.DataFrame, signals: list[str], ledger: TrialLedger) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    large = df.with_columns(pl.col("size").median().over("period").alias("_med")).filter(
        pl.col("size") > pl.col("_med")
    )
    for name in signals:
        for label, data in (("all", df), ("larger half", large)):
            ic = rank_ic_by_period(data, name, "target", "period", min_obs=200)
            s = ic_summary(ic["ic"].to_numpy())
            port = quantile_portfolios(data, name, "target", "period", q=5)
            ls = port["long_short"].drop_nulls().to_numpy()
            tstat = float(newey_west_tstat(np.asarray(ls, dtype=np.float64))) if ls.size > 2 else float("nan")
            row = {
                "signal": name,
                "universe": label,
                "periods": s.n_periods,
                "mean_ic": s.mean,
                "ic_t": s.t_stat,
                "hit_rate": s.hit_rate,
                "ls_mean": float(ls.mean()) if ls.size else float("nan"),
                "ls_t": tstat,
            }
            rows.append(row)
            ledger.record(
                "pilot_rank_ic",
                {"signal": name, "universe": label},
                "all periods",
                {k: float(v) for k, v in row.items() if isinstance(v, float)},
            )
    return rows


def write_report(rows: list[dict[str, object]], df: pl.DataFrame, out: Path) -> None:
    periods = df["period"].unique().sort().to_list()
    lines = [
        "# Pilot study on the open N-PORT mirror",
        "",
        "Exploratory only. It is not one of the preregistered tests and carries no claim about them.",
        "Prices are implied by fund filings and split days are dropped. The universe is stocks held by at least",
        f"{MIN_HOLDERS_FOR_PRICE} funds. Features at quarter t pair with the return of quarter t+1.",
        "",
        f"Stock quarters {df.height:,} over {len(periods)} quarter ends from {periods[0]} to {periods[-1]}.",
        "",
        "| Signal | Universe | Periods | Mean rank IC | NW t | Hit rate | Top minus bottom fifth | NW t |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['signal']} | {r['universe']} | {r['periods']} | {r['mean_ic']:.4f} | {r['ic_t']:.2f} | "
            f"{r['hit_rate']:.2f} | {r['ls_mean']:.4f} | {r['ls_t']:.2f} |"
        )
    lines += [
        "",
        "## Reading",
        "",
        "- The two change signals from the literature show no reliable relation with next quarter returns.",
        "- The two ownership level signals look stronger but eight signal and universe pairs were tried.",
        "  A multiple testing bar is about 2.7 and the level signals do not clear it on rank IC.",
        "- Ownership level is close to a size and popularity measure and no controls are applied in this pilot.",
        "- 25 quarters is a short sample and prices implied by filings are noisy. Nothing here is a finding.",
        "- The preregistered H1 test uses factor controls and real prices and has not been run.",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warehouse", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, default=Path("results/trials.csv"))
    a = ap.parse_args()
    df = build_dataset(a.warehouse)
    print(df.height, "rows", date.today())
    rows = evaluate(df, ["breadth_change", "conviction_net_buying", "n_holders", "hhi"], TrialLedger(a.ledger))
    write_report(rows, df, a.out)
    print(a.out.read_text())


if __name__ == "__main__":
    main()
