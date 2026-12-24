"""Export small JSON files for the interactive site under docs/data.

python scripts/export_site.py train-hedge   # retrain the D1 policies into runs/hedging (about 20 min)
python scripts/export_site.py all           # write every docs/data/*.json
python scripts/export_site.py vol hedging   # or only some of them
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
WH = ROOT / "data" / "warehouse"
HEDGE_DIR = ROOT / "runs" / "hedging"
sys.path.insert(0, str(ROOT / "scripts"))


def r6(x: float) -> float:
    """Round to 6 significant digits."""
    return float(f"{float(x):.6g}")


def write(name: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
    print(f"wrote {p.relative_to(ROOT)} {p.stat().st_size / 1024:.1f} KB")


# hedging


def _hedge_world() -> dict[str, Any]:
    import run_d1

    from holdingsalpha.hedging.heston import calibrate, call_price, implied_vols

    tgt, _ = run_d1.target(ROOT / "docs" / "surface.json")
    p = calibrate(tgt).params
    sigma = float(implied_vols(1.0, [1.0], run_d1.T, p)[0])
    premium = float(call_price(run_d1.S0, [run_d1.S0], run_d1.T, p)[0])
    return {"p": p, "sigma": sigma, "premium": premium}


def train_hedge() -> None:
    """Retrain one policy per cost with the run_d1 config and save the state dicts."""
    import run_d1
    import torch

    HEDGE_DIR.mkdir(parents=True, exist_ok=True)
    w = _hedge_world()
    threads = max(1, (os.cpu_count() or 4) // len(run_d1.COSTS_BPS))
    jobs = [(w["p"], w["sigma"], w["premium"], c / 1e4, 60, "cpu", threads) for c in run_d1.COSTS_BPS]
    with ProcessPoolExecutor(len(jobs)) as ex:
        for r in ex.map(run_d1.train_worker, jobs):
            c = round(r["cost"] * 1e4)
            torch.save(r["state"], HEDGE_DIR / f"policy_{c}bps.pt")
            print(f"cost {c} best epoch {r['best_epoch'] + 1} {r['seconds']:.0f}s", flush=True)
    p = w["p"]
    meta = {
        "heston": {k: getattr(p, k) for k in ("kappa", "theta", "xi", "rho", "v0")},
        "sigma": w["sigma"],
        "premium": w["premium"],
    }
    (HEDGE_DIR / "meta.json").write_text(json.dumps(meta, indent=1))


# volatility

VOL_MODELS = ["har", "ewma", "garch", "lstm", "tcn", "s4d", "patchtst"]
VOL_SERIES = ["har", "tcn", "s4d", "ewma", "garch"]
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS


def _md_tables(text: str, heading: str) -> list[list[str]]:
    """Rows of the first table under a markdown heading."""
    lines = text.split(heading, 1)[1].splitlines()
    rows: list[list[str]] = []
    for ln in lines:
        if ln.startswith("|"):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif rows:
            break
    return [r for r in rows[1:] if not set(r[0]) <= {"-"}]


def _ann(var: np.ndarray) -> list[float | None]:
    return [None if not np.isfinite(v) else round(100 * math.sqrt(365 * max(v, 0.0)), 2) for v in var]


def export_vol() -> None:
    import polars as pl

    text = (ROOT / "results" / "v1_volatility.md").read_text()
    summary: dict[str, dict[str, Any]] = {}
    for h, head in (("1", "## Horizon 1 hour"), ("24", "## Horizon 24 hours")):
        rows = _md_tables(text, head)
        summary[h] = {
            r[0]: {"qlike": float(r[1]), "dm_t": None if r[3] == "nan" else float(r[3]), "in_mcs": r[5] == "yes"}
            for r in rows
        }
    rv = pl.read_parquet(WH / "rv_hourly.parquet").select("ts", "symbol", "rv")
    start = 1704067200000  # 2024-01-01 UTC
    daily = (
        rv.filter(pl.col("ts") >= start)
        .with_columns((pl.col("ts") // DAY_MS * DAY_MS).alias("day"))
        .group_by("symbol", "day")
        .agg(pl.col("rv").sum().alias("realised"), pl.len().alias("n"))
        .filter(pl.col("n") == 24)
        .drop("n")
    )
    fc = {}
    for m in VOL_SERIES:
        f = pl.read_parquet(WH / "vol_forecasts" / f"{m}.parquet").filter(pl.col("horizon") == 24)
        f = f.filter(pl.col("ts") % DAY_MS == 23 * HOUR_MS)
        fc[m] = f.select("symbol", (pl.col("ts") + HOUR_MS).alias("day"), pl.col("forecast").alias(m))
    panel = daily
    for m in VOL_SERIES:
        panel = panel.join(fc[m], on=["symbol", "day"], how="inner")
    panel = panel.sort("symbol", "day")
    symbols = sorted(panel["symbol"].unique().to_list())
    series = {}
    for s in symbols:
        g = panel.filter(pl.col("symbol") == s)
        dates = [str(d) for d in g.select(pl.from_epoch("day", time_unit="ms").dt.date())["day"].to_list()]
        series[s] = {"dates": dates, "realised": _ann(g["realised"].to_numpy())}
        for m in VOL_SERIES:
            series[s][m] = _ann(g[m].to_numpy())
    write("vol.json", {"symbols": symbols, "models": VOL_MODELS, "summary": summary, "series": series})


# order flow

M1 = ROOT / "data" / "crypto" / "m1"
M1_NAMES = {"ofi_ols": "OFI OLS", "ofi_logit": "OFI logit", "logit": "logit", "hgb": "boosting",
            "deeplob": "DeepLOB", "transformer": "transformer"}  # fmt: skip


def export_orderflow() -> None:
    import polars as pl

    ev = json.loads((M1 / "eval.json").read_text())
    ll5 = {(m["sym"], m["h"], m["model"]): m["logloss"] for m in ev["m1b"]}
    summary = []
    for m in ev["metrics"]:
        ll = m.get("logloss") if m["grid"] == "5s" else ll5.get((m["sym"], m["h"], m["model"]))
        summary.append(
            {
                "symbol": m["sym"],
                "horizon_s": m["h"],
                "model": M1_NAMES[m["model"]],
                "accuracy": round(100 * m["acc_nz"], 2),
                "logloss": None if ll is None else round(ll, 4),
            }
        )
    trad = []
    for t in ev["trading"]:
        r = t["test"]
        fr = r.get("fill_rate")
        trad.append(
            {
                "symbol": t["sym"],
                "horizon_s": t["h"],
                "rule": "maker" if t["maker"] else "taker",
                "model": M1_NAMES[t["model"]],
                "threshold": t["thr"],
                "trades": r["trades"],
                "gross_bps": round(r["gross_bps"], 2),
                "net_bps": round(r["net_bps"], 2),
                "net_bps_per_day": round(r["net_bps_per_day"], 1),
                "fill_rate": None if fr is None else round(100 * fr, 1),
            }
        )
    sym, n = "BTCUSDT", 600
    preds = pl.read_parquet(M1 / "preds" / f"hgb_{sym}_test.parquet").select("ts", "day", "pd_1", "pu_1")
    best: tuple[int, str, int] = (-1, "", 0)
    for day in sorted(preds["day"].unique().to_list()):
        f = pl.read_parquet(M1 / "features" / sym / f"{day}.parquet", columns=["ts", "y_1"])
        moves = np.abs(f["y_1"].to_numpy())
        ts = f["ts"].to_numpy()
        csum = np.concatenate([[0], np.cumsum(moves)])
        for i in np.flatnonzero(ts % 60_000 == 0):
            if i + n <= len(ts) and ts[i + n - 1] - ts[i] == (n - 1) * 1000:
                k = int(csum[i + n] - csum[i])
                if k > best[0]:
                    best = (k, day, int(ts[i]))
    k, day, t0 = best
    cols = ["ts", "mid", "spread_bps", "qi", "ofi_1000", "y_1"]
    f = pl.read_parquet(M1 / "features" / sym / f"{day}.parquet", columns=cols)
    w = (
        f.filter((pl.col("ts") >= t0) & (pl.col("ts") < t0 + n * 1000))
        .join(preds.filter(pl.col("day") == day).drop("day"), on="ts", how="left")
        .sort("ts")
    )
    assert w.height == n and w["pu_1"].null_count() == 0
    start = pl.from_epoch(pl.Series([t0]), time_unit="ms").dt.strftime("%H:%M:%S")[0]
    replay = {
        "symbol": sym,
        "date": day,
        "start_utc": start,
        "t": list(range(n)),
        "mid": [round(v, 2) for v in w["mid"]],
        "spread_bps": [round(v, 4) for v in w["spread_bps"]],
        "qi": [round(v, 4) for v in w["qi"]],
        "ofi_1s": [round(v, 3) for v in w["ofi_1000"]],
        "p_up": [round(v, 4) for v in w["pu_1"]],
        "p_down": [round(v, 4) for v in w["pd_1"]],
        "next_move": [int(v) for v in w["y_1"]],
        "note": (
            f"Most active 10 minutes on the BTCUSDT test days: the window starting on a whole minute with the most"
            f" seconds where the mid moved over the next second ({k} of {n}). Probabilities are the 1 second"
            " gradient boosting model fit on training days only (2023-12-01 to 2024-01-24). This is the busiest stretch"
            " of the test days and the model is near chance here; on all BTCUSDT test days it is right 78.7 percent"
            " of the time."
        ),
    }
    write("orderflow.json", {"summary": summary, "tradability": trad, "replay": replay})


# desk


def _decisions(
    entries: list[dict[str, Any]], symbols: list[str], ts: Any, eq: dict[int, float], dd: dict[int, float] | None = None
) -> list[dict[str, Any]]:
    """Group agent trace entries by bar into one decision record each."""
    from datetime import UTC, datetime

    by_t: dict[int, list[dict[str, Any]]] = {}
    for e in entries:
        by_t.setdefault(int(e["t"]), []).append(e)
    out = []
    for t in sorted(by_t):
        es = by_t[t]

        def last(agent: str, kind: str, es: list[dict[str, Any]] = es) -> dict[str, Any]:
            hits = [e["payload"] for e in es if e["agent"] == agent and e["kind"] == kind]
            return hits[-1] if hits else {}

        def tool(agent: str, name: str, es: list[dict[str, Any]] = es) -> dict[str, Any]:
            hits = [e["payload"]["result"] for e in es if e["agent"] == agent and e["kind"] == "tool"
                    and e["payload"].get("name") == name]  # fmt: skip
            return hits[-1] if hits else {}

        res, rk, ex, order = (
            last("research", "answer"),
            last("risk", "answer"),
            last("execution", "answer"),
            last("desk", "order"),
        )
        views = res.get("views") if isinstance(res.get("views"), dict) else {}
        when = datetime.fromtimestamp(int(ts[t]) / 1000, UTC).strftime("%Y-%m-%d %H:%M")
        cost = tool("execution", "estimate_cost").get("immediate_bps")
        out.append(
            {
                "bar": t,
                "time": when,
                "views": {k: round(float(v), 4) for k, v in views.items() if isinstance(v, int | float)},
                "rationale": str(res.get("rationale", "no usable answer, fell back to no view")),
                "risk": {
                    "decision": str(rk.get("decision", "fallback")),
                    "scale": rk.get("scale"),
                    "reason": str(rk.get("reason", "no usable answer, full scale under hard limits")),
                    "notes": list(tool("risk", "check_risk").get("notes", [])),
                },
                "execution": {
                    "style": str(ex.get("style", "immediate")),
                    "reason": str(ex.get("reason", "no usable answer")),
                    "cost_bps": None if cost is None else round(float(cost), 3),
                },
                "target": dict(zip(symbols, order.get("target", []), strict=True)),
                "equity": eq.get(t),
                "drawdown": (dd or {}).get(t),
            }
        )
    return out


def export_desk() -> None:
    import re

    import run_desk

    from holdingsalpha.desk import desk, features, forecaster
    from holdingsalpha.desk.data import Panel
    from holdingsalpha.desk.llm import PolicyLLM
    from holdingsalpha.desk.risk import Limits

    old_path = ROOT / "docs" / "desk.json"
    old = json.loads(old_path.read_text()) if old_path.exists() else {"curves": {}}
    panel = Panel.load(WH / "desk_panel.npz")
    feat = features.build(panel)
    vol = features.vol_forecast(panel)
    start = run_desk.bar_index(panel, "2022-01-01")
    years = sorted({run_desk.bar_index(panel, f"{y}-01-01") for y in range(2022, 2027)})
    pred = forecaster.walk_forward(feat, panel.ret, [max(y, start) for y in years if y >= start], model="gru")
    end = len(panel) - 2
    lim = Limits()
    runs = {
        "forecast no risk layer": desk.run(panel, feat, pred, vol, start, end, None, lim, use_risk=False),
        "forecast with risk layer": desk.run(panel, feat, pred, vol, start, end, None, lim, use_risk=True),
        "agents (policy backend)": desk.run(panel, feat, pred, vol, start, end, PolicyLLM(), lim),
    }
    bh = np.cumprod(1 + np.nan_to_num(np.nanmean(panel.ret[start + 1 : end + 1], axis=1)))
    curves = {"equal weight buy and hold": bh, **{k: v.equity / 1_000_000.0 for k, v in runs.items()}}
    table = {"equal weight buy and hold": run_desk.stats(np.concatenate([[1.0], bh]))}
    table |= {k: run_desk.stats(v.equity / 1_000_000.0) for k, v in runs.items()}
    ets = runs["agents (policy backend)"].ts.astype(np.int64)
    daily = np.flatnonzero(ets % DAY_MS == 0)
    from datetime import UTC, datetime

    out_curves: dict[str, Any] = {
        "dates": [datetime.fromtimestamp(int(ets[i]) / 1000, UTC).strftime("%Y-%m-%d") for i in daily]
    }
    out_curves |= {k: [round(float(v[i]), 5) for i in daily] for k, v in curves.items()}
    pol = runs["agents (policy backend)"]
    eq = {start + i: round(float(x), 2) for i, x in enumerate(pol.equity)}
    # drawdown seen at decision time, from equity before the bar
    before = np.concatenate([[1_000_000.0], pol.equity[:-1]])
    dd_arr = 1.0 - before / np.maximum.accumulate(before)
    dd = {start + i: round(float(x), 4) for i, x in enumerate(dd_arr)}
    # first 120 bars, before the drawdown breaker flattens the book
    win = [e for e in pol.trace.entries if start <= int(e["t"]) < start + 120]
    decisions = _decisions(win, panel.symbols, panel.ts, eq, dd)
    first_flat = int(np.argmax(dd_arr >= lim.dd_flat)) if (dd_arr >= lim.dd_flat).any() else None
    md = (ROOT / "results" / "desk_backtest_gru.md").read_text()
    win = re.search(r"window of (\d+) bars", md)
    pol_f = re.search(r"\| policy \| ([\d,]+) \|", md)
    llm_f = re.search(r"\| ollama:\S+ \| ([\d,]+) \| [\d.]+% \| (\d+) \|", md)
    calls = re.search(r"in (\d+) of (\d+) agent calls", md)
    assert win and pol_f and llm_f and calls
    llm_window = {
        "bars": int(win.group(1)),
        "policy_final": float(pol_f.group(1).replace(",", "")),
        "llm_final": float(llm_f.group(1).replace(",", "")),
        "llm_fallbacks": int(llm_f.group(2)),
        "calls": int(calls.group(2)),
    }
    # the old docs/desk.json kept the last trace entries of the local model run
    llm_curve = old["curves"].get("llm", [])
    llm_dec = _decisions(old.get("trace", []), panel.symbols, panel.ts, {})[-20:]
    if llm_dec and llm_curve:
        llm_dec[-1]["equity"] = llm_window["llm_final"]
    obj = {
        "symbols": panel.symbols,
        "curves": out_curves,
        "table": table,
        "llm_window": llm_window,
        "window_note": (
            f"Decisions cover the first 120 bars of the backtest ({decisions[0]['time']} to {decisions[-1]['time']}"
            " UTC) while the desk still trades. The return forecaster has no edge. Equity drifts down until the"
            " drawdown breaker trips"
            + (
                ""
                if first_flat is None
                else f" at {datetime.fromtimestamp(int(panel.ts[start + first_flat]) / 1000, UTC):%Y-%m-%d}"
            )
            + " and later flattens the book. The most recent bars hold no positions."
        ),
        "decisions": decisions,
        "llm_decisions": llm_dec,
    }
    write("desk.json", obj)


# hedging export

HEDGE_METHODS = {"BS delta": "bs_delta", "No-trade band": "band", "Deep hedge": "deep"}
HEDGE_INPUTS = [
    "m = ln(S / K) / (sigma * sqrt(T)), T = steps * dt",
    "tau_frac = tau / T, tau = (steps - t) * dt for hedge step t = 0..steps-1",
    "pos = units held before this rebalance (0 at t = 0, else the previous output position)",
    "rv_dev = sqrt(rv) / sigma - 1, rv_0 = sigma^2, rv_t = lam * rv_(t-1) + (1 - lam) * ln(S_t / S_(t-1))^2 / dt,"
    " lam = 0.5^(1 / 5)",
    "bs_delta = Phi((ln(S / K) + 0.5 * sigma^2 * tau) / (sigma * sqrt(tau))), Phi the standard normal cdf",
]


def export_hedging() -> None:
    import run_d1
    import torch

    from holdingsalpha.hedging import deep
    from holdingsalpha.hedging.heston import HestonParams
    from holdingsalpha.hedging.simulate import simulate

    meta = json.loads((HEDGE_DIR / "meta.json").read_text())
    sigma = meta["sigma"]
    p = HestonParams(**meta["heston"])
    text = (ROOT / "results" / "d1_deep_hedging.md").read_text()
    table, band = [], {}
    for r in _md_tables(text, "## Test results"):
        c = int(r[0])
        table.append(
            {
                "cost_bps": c,
                "method": HEDGE_METHODS[r[1]],
                "mean": float(r[2]),
                "std": float(r[3]),
                "es95": float(r[4]),
                "turnover": float(r[5]),
            }
        )
        if r[7]:
            band[str(c)] = float(r[7])
    te = simulate(p, 1.0, run_d1.T, run_d1.DAYS, 64, run_d1.SEED_TEST, run_d1.SUBSTEPS)
    rv = deep.ewma_realised_var(te.S, te.dt, sigma**2)
    S = torch.tensor(te.S, dtype=torch.float64)
    rvt = torch.tensor(rv, dtype=torch.float64)
    m = deep.Market(1.0, sigma, te.dt, 0.0, 0.0)
    n = te.S.shape[1] - 1
    T = n * te.dt
    layers, tests = {}, {}
    for c in run_d1.COSTS_BPS:
        pol = deep.Policy()
        pol.load_state_dict(torch.load(HEDGE_DIR / f"policy_{c}bps.pt"))
        pol = pol.double()
        with torch.no_grad():
            _, held = deep.rollout(pol, S, rvt, m)
            for prm in pol.parameters():
                prm.copy_(torch.tensor(np.vectorize(r6)(prm.numpy()), dtype=torch.float64))
        lins = [mod for mod in pol.net if isinstance(mod, torch.nn.Linear)]
        layers[str(c)] = [
            {
                "W": [[r6(v) for v in row] for row in lin.weight.detach().numpy()],
                "b": [r6(v) for v in lin.bias.detach().numpy()],
                "act": "silu" if i < len(lins) - 1 else "none",
            }
            for i, lin in enumerate(lins)
        ]
        vecs = []
        for path, t in ((0, 0), (1, 7), (2, 15), (3, 22), (4, n - 1)):
            s = te.S[path, t]
            tau = (n - t) * te.dt
            v = sigma * math.sqrt(tau)
            d = 0.5 * math.erfc(-((math.log(s) + 0.5 * v * v) / v) / math.sqrt(2))
            pos = 0.0 if t == 0 else float(held[path, t - 1])
            x = [math.log(s) / (sigma * math.sqrt(T)), tau / T, pos, math.sqrt(rv[path, t]) / sigma - 1.0, d]
            with torch.no_grad():
                y = float(pol(torch.tensor([x], dtype=torch.float64))[0])
            vecs.append({"x": [float(f"{u:.17g}") for u in x], "y": y})
        tests[str(c)] = vecs
    obj = {
        "heston": {k: round(v, 6) for k, v in meta["heston"].items()},
        "s0": 1.0,
        "strike": 1.0,
        "days": run_d1.DAYS,
        "steps": n,
        "dt": te.dt,
        "bs_vol": round(sigma, 6),
        "rv_halflife_steps": 5.0,
        "costs_bps": run_d1.COSTS_BPS,
        "table": table,
        "band_width": band,
        "policy": {
            "inputs": HEDGE_INPUTS,
            "layers": layers,
            "output": "position = bs_delta + y where y is the single output of the last layer"
            " (test_vectors give this y). No clamp or squashing. Hidden layers: h = silu(W h_prev + b),"
            " silu(z) = z / (1 + exp(-z)). Float64, no input scaling beyond the formulas above.",
            "test_vectors": tests,
        },
    }
    write("hedging.json", obj)


# look-ahead audit


def export_audit() -> None:
    rows = json.loads((ROOT / "runs" / "audit" / "rows.json").read_text())
    out = [
        {"date": r["date"], "period": r["period"], "truth": round(r["truth"], 2), "answer": r["answer"]} for r in rows
    ]
    text = (ROOT / "results" / "lookahead_audit.md").read_text()
    # the direction question was not rerun, so its hit rate comes from the 100 date report
    hit = {r[0].split()[0]: float(r[4]) for r in _md_tables(text, "# Look-ahead audit")}
    summary = {}
    for tag in ("before", "after"):
        err = [abs(math.log(r["answer"] / r["truth"])) for r in rows if r["period"] == tag and r["answer"]]
        summary[tag] = {"median_abs_log_err": round(float(np.median(err)), 4), "hit_rate": hit[tag]}
    AUDIT_NOTE = (
        "These answers are a fresh run of the price question on 120 dates. The local model does not answer the same way"
        " every time. The report's 7.7 times comes from the original 200 question run in results/lookahead_audit.md."
    )
    write(
        "audit.json",
        {"model": "qwen2.5:7b", "cutoff": "2024-01-01", "rows": out, "summary": summary, "note": AUDIT_NOTE},
    )


def main() -> None:
    jobs = {
        "vol": export_vol,
        "orderflow": export_orderflow,
        "desk": export_desk,
        "hedging": export_hedging,
        "audit": export_audit,
    }
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["train-hedge", "all", *jobs])
    a = ap.parse_args()
    if "train-hedge" in a.what:
        train_hedge()
        return
    for k, fn in jobs.items():
        if "all" in a.what or k in a.what:
            fn()


if __name__ == "__main__":
    main()
