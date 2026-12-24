"""Backtest the agentic desk against simple baselines on eight hour perpetual futures bars.

python scripts/run_desk.py --root data/crypto/binance --out results/desk_backtest.md --json docs/desk.json
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from holdingsalpha.desk import desk, features, forecaster
from holdingsalpha.desk.data import Panel
from holdingsalpha.desk.llm import LLM, OllamaLLM, PolicyLLM
from holdingsalpha.desk.risk import Limits
from holdingsalpha.evaluation.newey_west import newey_west_tstat

BARS_YEAR = 3 * 365


def stats(eq: np.ndarray) -> dict[str, float]:
    r = np.diff(eq) / eq[:-1]
    sd = r.std(ddof=1)
    peak = np.maximum.accumulate(eq)
    return {
        "sharpe": float(r.mean() / sd * np.sqrt(BARS_YEAR)) if sd > 0 else 0.0,
        "ann_return": float((eq[-1] / eq[0]) ** (BARS_YEAR / len(r)) - 1),
        "max_dd": float((1 - eq / peak).max()),
        "t": float(newey_west_tstat(r)) if len(r) > 10 else 0.0,
    }


def bar_index(panel: Panel, day: str) -> int:
    ms = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)
    return int(np.searchsorted(panel.ts, ms))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--model", default="ridge", choices=["ridge", "gru"])
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--llm", default="", help="ollama model name for the agent run window")
    ap.add_argument("--llm-bars", type=int, default=90)
    a = ap.parse_args()
    cache = Path("data/warehouse/desk_panel.npz")
    if cache.exists():
        panel = Panel.load(cache)
    else:
        panel = Panel(a.root)
        panel.save(cache)
    feat = features.build(panel)
    vol = features.vol_forecast(panel)
    start = bar_index(panel, a.start)
    years = sorted({bar_index(panel, f"{y}-01-01") for y in range(int(a.start[:4]), 2027)})
    starts = [max(y, start) for y in years if y >= start]
    pred = forecaster.walk_forward(feat, panel.ret, starts, model=a.model)
    end = len(panel) - 2
    lim = Limits()
    runs = {
        "forecast no risk layer": desk.run(panel, feat, pred, vol, start, end, None, lim, use_risk=False),
        "forecast with risk layer": desk.run(panel, feat, pred, vol, start, end, None, lim, use_risk=True),
        "agents (policy backend)": desk.run(panel, feat, pred, vol, start, end, PolicyLLM(), lim),
    }
    bh = np.cumprod(1 + np.nan_to_num(np.nanmean(panel.ret[start + 1 : end + 1], axis=1)))
    table = {"equal weight buy and hold": stats(np.concatenate([[1.0], bh]))}
    for k, v in runs.items():
        table[k] = stats(v.equity / 1_000_000.0 if v.equity[0] > 10 else v.equity)
    lines = [
        "# Agentic desk backtest",
        "",
        f"Eight hour bars of USD-M perpetual futures for {len(panel.symbols)} symbols from {a.start}. A "
        f"{'GRU' if a.model == 'gru' else 'ridge'} forecaster is refit each January on earlier bars only. Costs are a",
        "4 bps taker fee plus square root impact and funding is paid or received each bar.",
        "Volatility target 20 percent.",
        "",
        "| strategy | Sharpe | annual return | max drawdown | NW t |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| {k} | {v['sharpe']:.2f} | {v['ann_return']:+.1%} | {v['max_dd']:.1%} | {v['t']:.2f} |"
            for k, v in table.items()
        ],
        "",
        f"Agent runs fell back to no view in {runs['agents (policy backend)'].fallbacks} of "
        f"{len(runs['agents (policy backend)'].equity)} bars.",
    ]
    if a.llm:
        end_llm = end
        s_llm = end - a.llm_bars
        llm: LLM = OllamaLLM(a.llm)
        pol = desk.run(panel, feat, pred, vol, s_llm, end_llm, PolicyLLM(), lim)
        res = desk.run(panel, feat, pred, vol, s_llm, end_llm, llm, lim)
        lines += [
            "",
            f"## Local model window of {a.llm_bars} bars",
            "",
            f"Backend {llm.name}. Same tools and same risk limits as the policy backend.",
            "",
            "| backend | final equity | max drawdown | fallbacks |",
            "| --- | --- | --- | --- |",
            f"| policy | {pol.equity[-1]:,.0f} | {stats(pol.equity)['max_dd']:.1%} | {pol.fallbacks} |",
            f"| {llm.name} | {res.equity[-1]:,.0f} | {stats(res.equity)['max_dd']:.1%} | {res.fallbacks} |",
        ]
        runs["llm"] = res
    lines += [
        "",
        "## Reading",
        "",
        "- The forecast uses only bars up to the decision time and refits only on earlier bars.",
        "- Agents can only reduce risk. Position caps and the drawdown breaker are enforced in code.",
        "- Rows come from one run on one sample. They are not a deployment claim.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if a.json:
        k = "llm" if "llm" in runs else "agents (policy backend)"
        r = runs[k]
        step = 6
        a.json.write_text(
            json.dumps(
                {
                    "symbols": panel.symbols,
                    "ts": [int(x) for x in r.ts[::step]],
                    "curves": {
                        n: [round(float(x), 5) for x in (v.equity / v.equity[0])[::step]] for n, v in runs.items()
                    },
                    "table": table,
                    "trace": r.trace.entries[-60:],
                }
            )
        )


if __name__ == "__main__":
    main()
