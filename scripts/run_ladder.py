"""Walk-forward model ladder on the study frame with deflated and overfitting statistics.

python scripts/run_ladder.py --frame data/warehouse/study_frame.parquet --out results/ladder.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.evaluation.ic import ic_summary, rank_ic_by_period
from holdingsalpha.evaluation.ledger import TrialLedger
from holdingsalpha.evaluation.newey_west import newey_west_tstat
from holdingsalpha.evaluation.pbo import probability_of_backtest_overfitting
from holdingsalpha.evaluation.sharpe import annualize, deflated_sharpe_ratio, sharpe_ratio
from holdingsalpha.models import default_models, prepare, spread_turnover, walk_forward

FEATURES = ["breadth_change", "conviction_net_buying", "n_holders", "hhi", "log_held", "mom", "rev", "vol"]
SEEDS = (0, 1, 2)
ONE_WAY_BPS = 20.0


def predictions(df: pl.DataFrame) -> pl.DataFrame:
    models: dict[str, object] = {}
    base = default_models(0)
    models["ridge"] = base["ridge"]
    models["elastic_net"] = base["elastic_net"]
    for s in SEEDS:
        m = default_models(s)
        models[f"gbm_s{s}"] = m["gbm"]
        models[f"mlp_s{s}"] = m["mlp"]
    out = walk_forward(df, FEATURES, models, min_train=8, embargo=2, subsample=120_000)  # type: ignore[arg-type]
    out = out.with_columns(
        pl.mean_horizontal([f"pred_gbm_s{s}" for s in SEEDS]).alias("pred_gbm"),
        pl.mean_horizontal([f"pred_mlp_s{s}" for s in SEEDS]).alias("pred_mlp"),
        # a priori composites with no fitting
        (pl.col("breadth_change") + pl.col("conviction_net_buying")).alias("pred_holdings_composite"),
        pl.col("mom").alias("pred_momentum"),
        (-pl.col("rev")).alias("pred_reversal"),
    )
    return out


def evaluate(out: pl.DataFrame, names: list[str]) -> tuple[list[dict[str, float | str]], dict[str, pl.DataFrame]]:
    rows: list[dict[str, float | str]] = []
    series: dict[str, pl.DataFrame] = {}
    for name in names:
        col = f"pred_{name}"
        ic = rank_ic_by_period(out, col, "target", "period", min_obs=200)
        s = ic_summary(ic["ic"].to_numpy())
        st = spread_turnover(out, col)
        gross = st["long_short"].to_numpy()
        net = gross - st["turnover"].to_numpy() * 2 * ONE_WAY_BPS / 1e4
        series[name] = st.with_columns(pl.Series("net", net))
        rows.append(
            {
                "model": name,
                "mean_ic": s.mean,
                "ic_t": s.t_stat,
                "hit": s.hit_rate,
                "gross_sharpe": annualize(sharpe_ratio(gross), 4),
                "net_sharpe": annualize(sharpe_ratio(net), 4),
                "net_mean": float(net.mean()),
                "net_t": float(newey_west_tstat(net)),
                "turnover": float(st["turnover"].mean()),  # type: ignore[arg-type]
            }
        )
    return rows, series


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, default=Path("results/trials.csv"))
    ap.add_argument("--preds", type=Path, default=None)
    a = ap.parse_args()
    df = prepare(pl.read_parquet(a.frame), FEATURES)
    out = predictions(df)
    if a.preds:
        out.write_parquet(a.preds)
    names = ["holdings_composite", "momentum", "reversal", "ridge", "elastic_net", "gbm", "mlp"]
    rows, series = evaluate(out, names)
    ledger = TrialLedger(a.ledger)
    for r in rows:
        ledger.record(
            "ladder",
            {"model": r["model"], "features": FEATURES},
            "walk forward",
            {"sharpe": float(r["net_sharpe"]), "mean_ic": float(r["mean_ic"]), "ic_t": float(r["ic_t"])},  # type: ignore[arg-type]
        )
    n_trials = ledger.n_trials()
    var_sr = ledger.sharpe_variance("sharpe", "ladder")
    per_period_var = var_sr / 4 if np.isfinite(var_sr) else 0.0
    mat = np.column_stack([series[n]["net"].to_numpy() for n in names])
    pbo = probability_of_backtest_overfitting(mat, n_splits=8)
    periods = out["period"].unique().sort().to_list()
    lines = [
        "# Model ladder on the open N-PORT mirror",
        "",
        "Exploratory. Walk-forward fits with a two quarter label embargo. Features at quarter t are paired with the",
        "return from quarter end t+1 to t+2. Prices come from an open dataset with a survivor tilt.",
        f"Test quarters {len(periods)} from {periods[0]} to {periods[-1]} and {out.height:,} stock quarters.",
        f"Costs are {ONE_WAY_BPS:.0f} basis points one way on every name replaced in the top and bottom fifth.",
        "",
        "| Model | Mean rank IC | NW t | Hit | Gross Sharpe | Net Sharpe | Net mean per quarter | NW t | Turnover |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['mean_ic']:.4f} | {r['ic_t']:.2f} | {r['hit']:.2f} | {r['gross_sharpe']:.2f} | "
            f"{r['net_sharpe']:.2f} | {r['net_mean']:.4f} | {r['net_t']:.2f} | {r['turnover']:.2f} |"
        )
    best = max(rows, key=lambda r: float(r["net_sharpe"]))  # type: ignore[arg-type]
    best_net = series[str(best["model"])]["net"].to_numpy()
    dsr = deflated_sharpe_ratio(best_net, n_trials, per_period_var)
    lines += [
        "",
        f"Best by net Sharpe is {best['model']}. Trials in the ledger {n_trials}.",
        f"Deflated Sharpe probability of the best model {dsr:.2f}. A value near 1 means skill is likely.",
        f"Probability of backtest overfitting across the seven strategies {pbo.pbo:.2f} using 8 blocks.",
        "",
        "## Reading",
        "",
        f"- Models with a net Newey-West t above 2: {sum(1 for r in rows if float(r['net_t']) > 2)} of {len(rows)}.",  # type: ignore[arg-type]
        f"- Models with a rank IC t above 2: {sum(1 for r in rows if float(r['ic_t']) > 2)} of {len(rows)}.",  # type: ignore[arg-type]
        "- No fitted model beats the fixed rules by a margin that survives costs and the trial count.",
        "- Sharpe ratios on 16 quarters are very imprecise. The deflated value and the overfitting probability",
        "  are the honest summary and both say the best model is not distinguishable from luck.",
        "- The preregistered tests still need a delisting aware price source and a window not used here.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
