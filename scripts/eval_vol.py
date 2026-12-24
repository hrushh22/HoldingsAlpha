"""Run the classical V1 baselines and evaluate every forecast file against HAR.

python scripts/eval_vol.py            # fit baselines if missing then evaluate
python scripts/eval_vol.py --refit    # refit the baselines first
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from holdingsalpha.vol import baselines as bl
from holdingsalpha.vol import evaluate as ev
from holdingsalpha.vol.data import load_rv

ROOT = Path(__file__).resolve().parents[1]
RV = ROOT / "data" / "warehouse" / "rv_hourly.parquet"
FC_DIR = ROOT / "data" / "warehouse" / "vol_forecasts"
OUT = ROOT / "results" / "v1_volatility.md"
BASELINES = ("ewma", "garch", "har")
DEEP_HINT = ("lstm", "tcn", "patchtst", "ssm", "mamba", "kronos")
TEST_YEAR = 2024
VAL_YEAR = 2023


Model = Callable[[bl.Grid, int], dict[int, NDArray[np.float64]]]


def har_model(g: bl.Grid, cutoff: int, spec: dict[int, bool]) -> dict[int, NDArray[np.float64]]:
    return bl.har_forecasts(g, cutoff, spec)


def day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d")


def run_baselines(rv: pl.DataFrame) -> dict[str, dict[int, bool]]:
    """Fit and write ewma, garch and har forecasts. Returns the HAR spec chosen per symbol."""
    out: dict[str, list[pl.DataFrame]] = {m: [] for m in BASELINES}
    specs: dict[str, dict[int, bool]] = {}
    spec_detail: dict[str, dict[str, list[float]]] = {}
    for sym in rv["symbol"].unique().sort().to_list():
        df = rv.filter(pl.col("symbol") == sym)
        g = bl.to_grid(df)
        choice = bl.choose_har_spec(g, VAL_YEAR)
        specs[sym] = {h: c[0] for h, c in choice.items()}
        spec_detail[sym] = {str(h): [c[1], c[2]] for h, c in choice.items()}
        models: dict[str, Model] = {
            "ewma": bl.ewma_forecasts,
            "garch": bl.garch_forecasts,
            "har": partial(har_model, spec=specs[sym]),
        }
        for name, fn in models.items():
            fc = bl.observed_only(bl.walk_forward(g, fn, TEST_YEAR), df)
            out[name].append(fc.with_columns(pl.lit(sym).alias("symbol")))
        print(f"{sym} har log by horizon {specs[sym]}", flush=True)
    for name, parts in out.items():
        ev.write_forecasts(pl.concat(parts), FC_DIR / f"{name}.parquet")
    (FC_DIR / "har_spec.json").write_text(json.dumps(spec_detail, indent=1))
    return specs


def fmt(x: float, d: int = 4) -> str:
    return "nan" if not np.isfinite(x) else f"{x:.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rv = load_rv(RV)
    if a.refit or not all((FC_DIR / f"{m}.parquet").exists() for m in BASELINES):
        run_baselines(rv)
    spec = json.loads((FC_DIR / "har_spec.json").read_text())
    fcs = ev.read_forecasts(FC_DIR)
    names = sorted(fcs, key=lambda n: (n not in BASELINES, n))
    deep = [n for n in names if n not in BASELINES]
    tgt = ev.targets(rv)
    losses = ev.loss_panel(fcs, tgt, start_ms=bl.year_start_ms(TEST_YEAR))
    t0, t1 = int(losses["ts"].min()), int(losses["ts"].max())  # type: ignore[arg-type]

    lines = ["# V1 volatility forecasting", ""]
    interim = not deep
    if interim:
        lines += ["Status: interim. Only the classical baselines are in. The deep models are not yet evaluated.", ""]
    syms = sorted(losses["symbol"].unique().to_list())
    lines += [
        "Study V1 of Amendment 1 in results/preregistration.md. The claims and tests are as written there.",
        "",
        f"Data: one minute klines of USD-M perpetuals from data.binance.vision verified by sha256 checksum for "
        f"{' '.join(syms)}. Hourly realised variance is the sum of squared one minute log returns. "
        "Hours with fewer than 50 minutes are dropped.",
        "",
        f"Test sample: {day(t0)} to {day(t1)} on the rows every model covers. "
        f"Models are refit each 1 January on all earlier data. The first fit uses data to 2023-12-31. "
        "Loss is QLIKE on variance. Pooled numbers average the loss across symbols each hour first.",
        "",
    ]
    har_logs = {h: sum(1 for s in spec.values() if s[h][0] <= s[h][1]) for h in ("1", "24")}
    lines += [
        "HAR form: fitted by OLS on log rv with a lognormal mean correction and on rv in levels. "
        f"The form with the lower QLIKE on {VAL_YEAR} (fit on earlier data) is kept per symbol and horizon. "
        f"The log form won for {har_logs['1']} of {len(spec)} symbols at 1 hour and "
        f"{har_logs['24']} of {len(spec)} at 24 hours.",
        "",
        "EWMA is RiskMetrics smoothing of hourly rv with the decay chosen by QLIKE on the fitting data. "
        "Its 24 hour forecast is 24 times the one hour forecast. GARCH(1,1) is fitted by Gaussian maximum likelihood "
        "on hourly log returns with zero mean.",
        "",
    ]
    verdicts: dict[int, dict[str, object]] = {}
    for h in (1, 24):
        ts, mat = ev.pooled_series(losses, h, names)
        har = names.index("har")
        lags = ev.dm_lags(mat.shape[0], h)
        block = 24 if h == 1 else 120
        mcs = ev.model_confidence_set(mat, names, alpha=0.10, block_len=block, n_boot=a.boot, seed=h)
        lines += [f"## Horizon {h} hour{'s' if h > 1 else ''}", "", f"Hours in the pooled sample: {mat.shape[0]}.", ""]
        lines += ["| model | QLIKE | ratio to HAR | DM t vs HAR | MCS p | in 10% MCS |", "|---|---|---|---|---|---|"]
        dm = {}
        for j, n in enumerate(names):
            mean = float(mat[:, j].mean())
            if j == har:
                t = float("nan")
            else:
                _, t = ev.diebold_mariano(mat[:, j], mat[:, har], lags)
            dm[n] = (mean, t)
            lines.append(
                f"| {n} | {fmt(mean)} | {fmt(mean / mat[:, har].mean(), 3)} | {fmt(t, 2)} | "
                f"{fmt(mcs.pvalues[n], 3)} | {'yes' if n in mcs.included else 'no'} |"
            )
        lines += [
            "",
            f"DM uses Newey-West errors with {lags} lags. A negative t means the model has lower loss than HAR. "
            f"The MCS uses the Tmax statistic with {a.boot} moving block bootstrap draws of length {block} hours.",
            "",
        ]
        verdicts[h] = {"dm": dm, "mcs": mcs}
        lines += ["Per symbol QLIKE:", "", "| symbol | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        sub = losses.filter(pl.col("horizon") == h)
        for s in syms:
            row = sub.filter(pl.col("symbol") == s)
            lines.append(f"| {s} | " + " | ".join(fmt(float(np.mean(row[n].to_numpy()))) for n in names) + " |")
        lines.append("")

    lines += ["## Verdicts", ""]
    dm24 = verdicts[24]["dm"]
    assert isinstance(dm24, dict)
    winners = [n for n in deep if dm24[n][0] < dm24["har"][0] and dm24[n][1] < -2]
    if not deep:
        v1a = "V1-a: not supported in this interim run. No deep model forecast is in yet so the claim cannot hold yet."
    elif winners:
        v1a = f"V1-a: supported. {' '.join(winners)} beat HAR at 24 hours pooled with a DM t below minus 2."
    else:
        best = min(deep, key=lambda n: dm24[n][0])
        v1a = (
            f"V1-a: not supported. The best deep model at 24 hours is {best} with DM t {fmt(dm24[best][1], 2)} "
            "against HAR which does not clear minus 2."
        )
    mcs1 = verdicts[1]["mcs"]
    assert isinstance(mcs1, ev.MCSResult)
    if "har" in mcs1.included:
        v1b = (
            f"V1-b: not supported. HAR stays in the 10 percent MCS at 1 hour with p {fmt(mcs1.pvalues['har'], 3)}. "
            f"The set is {' '.join(mcs1.included)}."
        )
    else:
        v1b = (
            f"V1-b: supported. HAR is excluded from the 10 percent MCS at 1 hour with p {fmt(mcs1.pvalues['har'], 3)}. "
            f"The set is {' '.join(mcs1.included)}."
        )
    if interim:
        v1b += " This is among the baselines only and will be rerun when the deep models are in."
    note = (
        "Reading note: the preregistered HAR has daily weekly and monthly terms only. It has no last hour term "
        "and no time of day effect. At one hour it reacts slowly to a new shock "
        "while EWMA and GARCH update every hour. "
        "That is why HAR is weak at one hour and strong at 24 hours. V1-b can therefore be met by a classical model "
        "alone and says little about the deep models on its own."
    )
    lines += [v1a, "", v1b, "", note, "", "V1-c is evaluated in the desk risk layer and is not part of this file.", ""]
    OUT.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
