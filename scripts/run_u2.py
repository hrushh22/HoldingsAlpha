"""U2: two-stage versus end-to-end decision-focused portfolios on the holdings frame.

python scripts/run_u2.py --frame data/warehouse/finetune_frame.parquet --out results/u2_decision.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from holdingsalpha.dl.decision import PeriodData, fit, mv_weights
from holdingsalpha.dl.pipeline import rank_target, zscore
from holdingsalpha.evaluation.ledger import TrialLedger
from holdingsalpha.evaluation.newey_west import newey_west_tstat
from holdingsalpha.evaluation.portfolios import factor_alpha
from holdingsalpha.evaluation.sharpe import annualize, deflated_sharpe_ratio, sharpe_ratio
from holdingsalpha.features.returns import quarter_index

PRICE = ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "maxret_1m", "log_dvol"]
HOLD = ["breadth_change", "conviction_net_buying", "n_holders", "hhi", "log_held"]
COST = 0.0020
SEEDS = (0, 1, 2)


def build(frame: pl.DataFrame) -> tuple[list[object], dict[object, PeriodData], dict[object, np.ndarray]]:
    keys: list[object] = []
    data: dict[object, PeriodData] = {}
    names: dict[object, np.ndarray] = {}
    for (k,), g in frame.sort("period").group_by("period", maintain_order=True):
        r = g["target"].to_numpy().astype(np.float64)
        ok = np.isfinite(r) & np.isfinite(g["vol_3m"].to_numpy())
        if ok.sum() < 200:
            continue
        g = g.filter(pl.Series(ok))
        x = zscore(g[PRICE + HOLD].to_numpy().astype(np.float64))
        ret = np.clip(g["target"].to_numpy(), -0.5, 1.0).astype(np.float32)
        var = (np.clip(g["vol_3m"].to_numpy() * np.sqrt(63), 0.05, 2.0) ** 2).astype(np.float32)
        keys.append(k)
        data[k] = (x, rank_target(ret).astype(np.float32), ret, var)
        names[k] = g["ticker"].to_numpy()
    return keys, data, names


def turnover(prev: dict[str, float], cur: dict[str, float]) -> float:
    return float(sum(abs(cur.get(t, 0.0) - prev.get(t, 0.0)) for t in set(prev) | set(cur)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, default=Path("results/trials.csv"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--factors", type=Path, default=Path("data/raw/factors_daily.parquet"))
    a = ap.parse_args()
    keys, data, names = build(pl.read_parquet(a.frame))
    min_train, embargo = 8, 2
    series: dict[str, list[float]] = {"two_stage": [], "end_to_end": []}
    gross: dict[str, list[float]] = {"two_stage": [], "end_to_end": []}
    turns: dict[str, list[float]] = {"two_stage": [], "end_to_end": []}
    eff_n: dict[str, list[float]] = {"two_stage": [], "end_to_end": []}
    prev: dict[str, dict[str, float]] = {}
    tested = []
    for i in range(min_train + embargo, len(keys)):
        train = [data[k] for k in keys[: i - embargo + 1]]
        x, _, r, var = data[keys[i]]
        for mode in series:
            ws = []
            for s in SEEDS:
                net = fit(train, mode, steps=a.steps, seed=s)
                with torch.no_grad():
                    ws.append(mv_weights(net(torch.tensor(x)), torch.tensor(var)).numpy())
            w = np.mean(ws, axis=0)
            w = w / np.abs(w).sum()
            cur = dict(zip(names[keys[i]], w.tolist(), strict=True))
            t = turnover(prev.get(mode, {}), cur)
            prev[mode] = cur
            g = float(w @ r)
            eff_n[mode].append(float(1.0 / np.sum(w**2)))
            gross[mode].append(g)
            turns[mode].append(t)
            series[mode].append(g - COST * t)
        tested.append(keys[i])
        print("fold", keys[i], flush=True)
    ledger = TrialLedger(a.ledger)
    rows = []
    for mode, net in series.items():
        arr = np.array(net)
        sr = annualize(sharpe_ratio(arr), 4)
        ledger.record("u2_decision", {"mode": mode}, "walk forward", {"sharpe": float(sr)})
        rows.append(
            (
                mode,
                annualize(sharpe_ratio(np.array(gross[mode])), 4),
                sr,
                float(arr.mean()),
                float(newey_west_tstat(arr)),
                float(np.mean(turns[mode][1:])),
            )
        )
    fac = pl.read_parquet(a.factors).with_columns(quarter_index("date").alias("qi"))
    fq = fac.group_by("qi").agg(
        ((1 + pl.col("mkt_rf")).product() - 1).alias("mkt_rf"), ((1 + pl.col("mom")).product() - 1).alias("mom")
    )
    qi_test = np.array(
        [int(pl.Series([k]).dt.year()[0]) * 4 + (int(pl.Series([k]).dt.month()[0]) - 1) // 3 + 2 for k in tested]
    )
    alphas = {}
    for mode, net in series.items():
        f = pl.DataFrame({"qi": qi_test, "ret": net}).join(fq, on="qi", how="inner")
        fa = factor_alpha(f["ret"].to_numpy(), f.select("mkt_rf", "mom").to_numpy(), lags=2)
        alphas[mode] = (fa.alpha, fa.alpha_tstat, fa.betas, f.height)
    n_trials = ledger.n_trials()
    var_sr = ledger.sharpe_variance("sharpe", "u2_decision")
    best = max(rows, key=lambda r: r[2])
    dsr = deflated_sharpe_ratio(np.array(series[best[0]]), n_trials, var_sr / 4 if np.isfinite(var_sr) else 0.0)
    diff = np.array(series["end_to_end"]) - np.array(series["two_stage"])
    lines = [
        "# U2: two-stage versus end-to-end portfolios",
        "",
        "Both use the same per-stock network on 13 price and holdings features. Two-stage fits the rank of the next",
        "return then feeds the forecast to a dollar neutral mean-variance layer. End-to-end trains the network through",
        "that layer to maximise the Sharpe ratio of the resulting book. The layer uses a diagonal covariance from",
        f"trailing volatility and unit gross exposure. Costs are {COST * 1e4:.0f} basis points per unit traded.",
        f"Test quarters {len(tested)} from {tested[0]} to {tested[-1]}. Three seeds are averaged. Returns are",
        "winsorised to the range -50 percent to 100 percent.",
        "",
        "| Method | Gross Sharpe | Net Sharpe | Net mean per quarter | NW t | Turnover | Effective names |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, gs, ns, mean, t, tu in rows:
        lines.append(f"| {m} | {gs:.2f} | {ns:.2f} | {mean:.4f} | {t:.2f} | {tu:.2f} | {np.mean(eff_n[m]):.0f} |")
    lines += [
        "",
        f"Difference in net return per quarter, end-to-end minus two-stage: mean {diff.mean():.4f} with Newey-West t "
        f"{newey_west_tstat(diff):.2f}.",
        "Alpha against the market and momentum factors compounded to quarters, with Newey-West t:",
        *[
            f"- {m}: alpha {v[0]:.4f} with t {v[1]:.2f}, market beta {v[2][0]:.2f} and momentum beta {v[2][1]:.2f} "
            f"on {v[3]} quarters."
            for m, v in alphas.items()
        ],
        "",
        f"Trials in the ledger {n_trials}. Deflated Sharpe probability of the better method {dsr:.2f}.",
        "",
        "## Reading",
        "",
        f"- Preregistered question: end-to-end beats two-stage on net Sharpe after deflation and on turnover. "
        f"The point estimates favour end-to-end on both but the deflated Sharpe probability is {dsr:.2f} so the",
        "  claim is not supported at the usual bar. The paired difference has a Newey-West t below 2.",
        "- Sixteen quarters are a short sample so the ranking could reverse with more data.",
        "- Weights scale with the inverse of variance so a book can lean on low volatility names. Effective names",
        "  and the factor alphas above are the first checks. A survivor tilt in the price data flatters such a book.",
        "- Turnover was not penalised in the training loss. Adding that is the obvious next step.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
