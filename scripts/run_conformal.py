"""Split conformal and adaptive conformal intervals on walk-forward rank predictions, scored by calendar year.

python scripts/run_conformal.py --preds data/warehouse/ladder_preds.parquet --out results/conformal.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.conformal.split import conformal_quantile
from holdingsalpha.evaluation.ledger import TrialLedger

ALPHA = 0.1
GAMMA = 0.05
WARMUP = 4


def run(preds: pl.DataFrame, y_col: str, pred_col: str, scale_col: str | None = None) -> pl.DataFrame:
    """Per period coverage and width of split and adaptive intervals.

    Scores are absolute errors divided by scale_col when given so intervals widen with volatility.
    """
    periods = preds["period"].unique().sort().to_list()
    scores: list[np.ndarray] = []
    fixed: np.ndarray | None = None
    a_t = ALPHA
    rows = []
    for i, p in enumerate(periods):
        g = preds.filter(pl.col("period") == p)
        y = g[y_col].to_numpy()
        pred = g[pred_col].to_numpy() if pred_col else np.zeros_like(y)
        scale = g[scale_col].to_numpy() if scale_col else np.ones_like(y)
        resid = np.abs(y - pred) / scale
        if i == WARMUP:
            fixed = np.concatenate(scores)
        if i >= WARMUP and fixed is not None:
            hist = np.concatenate(scores)
            q_split = conformal_quantile(fixed, ALPHA)
            level = min(1.0, max(0.0, 1.0 - a_t))
            q_aci = float(np.quantile(hist, level, method="higher"))
            for name, q in (("split", q_split), ("aci", q_aci)):
                rows.append(
                    {"period": p, "method": name, "coverage": float(np.mean(resid <= q)), "width": 2 * q, "n": len(y)}
                )
            a_t = a_t + GAMMA * (ALPHA - float(np.mean(resid > q_aci)))
        scores.append(resid)
    return pl.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frame", type=Path, default=Path("data/warehouse/study_frame.parquet"))
    ap.add_argument("--model", default="pred_mlp")
    ap.add_argument("--ledger", type=Path, default=Path("results/trials.csv"))
    a = ap.parse_args()
    preds = pl.read_parquet(a.preds).select("ticker", "period", "target", "rank_target", a.model)
    frame = pl.read_parquet(a.frame).select("ticker", "period", "vol")
    preds = preds.join(frame, on=["ticker", "period"], how="inner").with_columns(
        pl.col("target").clip(-0.9, 3.0), pl.col("vol").clip(0.005, None)
    )
    res = run(preds, "target", "", "vol").with_columns(pl.col("period").dt.year().alias("year"))
    by_year = (
        res.group_by("year", "method")
        .agg((pl.col("coverage") * pl.col("n")).sum() / pl.col("n").sum(), pl.col("width").mean())
        .sort("year", "method")
    )
    lines = [
        "# Conformal coverage on walk-forward predictions",
        "",
        "Target is the raw next quarter stock return with a zero point forecast and the score is the absolute return",
        "divided by the stock's trailing quarterly volatility. Intervals are the return forecast plus or minus the",
        f"score quantile times volatility. The target level is {1 - ALPHA:.0%} coverage. Split conformal freezes its",
        f"calibration after {WARMUP} quarters. Adaptive conformal grows its history and moves its level with step",
        f"{GAMMA} using each quarter's miss rate. A rank target was also tried and holds coverage trivially because",
        "ranks are uniform in every quarter so it cannot test shift.",
        "",
        "| Year | Split coverage | Adaptive coverage | Split width | Adaptive width |",
        "|---|---|---|---|---|",
    ]
    years = sorted(by_year["year"].unique().to_list())
    within = {"split": 0, "aci": 0}
    failed_split = 0
    rescued = 0
    for y in years:
        s = by_year.filter((pl.col("year") == y) & (pl.col("method") == "split")).row(0, named=True)
        c = by_year.filter((pl.col("year") == y) & (pl.col("method") == "aci")).row(0, named=True)
        ok_s = abs(s["coverage"] - (1 - ALPHA)) <= 0.02
        ok_a = abs(c["coverage"] - (1 - ALPHA)) <= 0.02
        within["split"] += ok_s
        within["aci"] += ok_a
        failed_split += not ok_s
        rescued += (not ok_s) and ok_a
        lines.append(f"| {y} | {s['coverage']:.3f} | {c['coverage']:.3f} | {s['width']:.3f} | {c['width']:.3f} |")
    lines += [
        "",
        f"Years within 2 points of target: split {within['split']} of {len(years)} and adaptive {within['aci']} of "
        f"{len(years)}.",
        "",
        f"Of the {failed_split} years where split conformal missed the 2 point band adaptive conformal restored "
        f"{rescued}. The preregistered claim needs all of them so it is "
        f"{'supported' if failed_split and rescued == failed_split else 'not supported'} here.",
        "Widths are in units of trailing daily volatility. Years have few quarters so each coverage figure is noisy.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())
    TrialLedger(a.ledger).record(
        "conformal",
        {"model": a.model, "alpha": ALPHA, "gamma": GAMMA},
        "walk forward",
        {"split_years_ok": float(within["split"]), "aci_years_ok": float(within["aci"])},
    )


if __name__ == "__main__":
    main()
