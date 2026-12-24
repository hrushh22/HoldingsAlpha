"""V1-c: the desk risk layer with the best V1 volatility forecast against the 21 bar estimate.

python scripts/run_v1c.py --model tcn --out results/v1c_desk_vol.md
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.desk import desk, features, forecaster
from holdingsalpha.desk.data import Panel
from holdingsalpha.desk.risk import Limits

BARS_YEAR = 3 * 365
HOUR = 3_600_000


def deep_vol(panel: Panel, path: Path) -> np.ndarray:
    """Per bar volatility from the 24 hour variance forecast made at the bar close."""
    f = pl.read_parquet(path).filter(pl.col("horizon") == 24)
    out = np.full(panel.close.shape, np.nan)
    for j, s in enumerate(panel.symbols):
        g = f.filter(pl.col("symbol") == s)
        m = dict(zip(g["ts"].to_list(), g["forecast"].to_list(), strict=True))
        for t, ts in enumerate(panel.ts):
            v = m.get(int(ts) + 7 * HOUR)  # hour ending at the bar close
            if v is not None and v > 0:
                out[t, j] = np.sqrt(v / 3.0)
    return out


def track(eq: np.ndarray, window: int = 270) -> dict[str, float]:
    r = np.diff(eq) / eq[:-1]
    roll = np.array([r[i - window : i].std(ddof=1) * np.sqrt(BARS_YEAR) for i in range(window, len(r) + 1)])
    sd = r.std(ddof=1)
    return {
        "realised_vol": float(sd * np.sqrt(BARS_YEAR)),
        "mean_abs_gap": float(np.mean(np.abs(roll - 0.20))),
        "sharpe": float(r.mean() / sd * np.sqrt(BARS_YEAR)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="tcn")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    panel = Panel.load(Path("data/warehouse/desk_panel.npz"))
    feat = features.build(panel)
    base_vol = features.vol_forecast(panel)
    dv = deep_vol(panel, Path(f"data/warehouse/vol_forecasts/{a.model}.parquet"))
    ms = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)
    start = int(np.searchsorted(panel.ts, ms))
    end = int(np.max(np.where(np.isfinite(dv).all(axis=1))[0]))
    dv = np.where(np.isfinite(dv), dv, base_vol)
    starts = [
        int(np.searchsorted(panel.ts, int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000)))
        for y in (2024, 2025, 2026)
    ]
    pred = forecaster.walk_forward(feat, panel.ret, starts, model="ridge")
    lim = Limits()
    res = {}
    for name, v in (("21 bar estimate", base_vol), (f"{a.model} forecast", dv)):
        res[name] = track(desk.run(panel, feat, pred, v, start, end, None, lim, use_risk=True).equity)
    b, d = res["21 bar estimate"], res[f"{a.model} forecast"]
    ok = d["mean_abs_gap"] < b["mean_abs_gap"] and d["sharpe"] >= b["sharpe"] - 0.1
    lines = [
        "# V1-c: deep volatility forecast inside the desk risk layer",
        "",
        "The desk with the ridge forecaster and the hard risk limits is run twice from 2024-01-01. Only the volatility",
        "input to the 20 percent volatility target changes: the 21 bar rolling estimate",
        f"or the {a.model} 24 hour forecast made at the bar close. The gap is the mean absolute difference",
        "between the 90 day rolling realised volatility",
        "of the desk and the 20 percent target.",
        "",
        "| volatility input | realised volatility | mean abs gap to target | Sharpe |",
        "| --- | --- | --- | --- |",
        *[f"| {k} | {v['realised_vol']:.1%} | {v['mean_abs_gap']:.1%} | {v['sharpe']:.2f} |" for k, v in res.items()],
        "",
        f"V1-c: {'supported' if ok else 'not supported'}.",
        "The preregistered test asks for a smaller gap to the target and a Sharpe no more than 0.1 lower.",
        "",
        "- Sharpe is negative in both runs because the return forecaster has no edge. The study is about risk control.",
        "- The drawdown breaker and caps act in both runs and can mask part of the difference.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
