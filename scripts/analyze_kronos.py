"""Compare zero shot Kronos with ridge and a GRU on next bar cross sectional ranking.

python scripts/analyze_kronos.py --root data/crypto/binance --preds runs/kronos/kronos_preds.parquet
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from holdingsalpha.desk import features, forecaster
from holdingsalpha.desk.data import Panel
from holdingsalpha.evaluation.newey_west import newey_west_tstat

ROOT = Path(__file__).resolve().parents[1]
FEE = 4e-4
BARS_YEAR = 3 * 365


def bar_index(panel: Panel, day: str) -> int:
    ms = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)
    return int(np.searchsorted(panel.ts, ms))


def rank_ics(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    out = []
    for p, r in zip(pred, real, strict=True):
        ok = np.isfinite(p) & np.isfinite(r)
        out.append(spearmanr(p[ok], r[ok])[0] if ok.sum() >= 4 and np.ptp(p[ok]) > 0 else np.nan)
    return np.asarray(out)


def long_short(pred: np.ndarray, real: np.ndarray, k: int = 2) -> np.ndarray:
    """Equal weight top k minus bottom k each bar. Fee is charged on turnover of the book."""
    w = np.zeros_like(pred)
    prev = np.zeros(pred.shape[1])
    net = []
    for i, (p, r) in enumerate(zip(pred, real, strict=True)):
        if np.isfinite(p).all():
            o = np.argsort(p)
            w[i, o[-k:]], w[i, o[:-k]] = 1 / k, 0.0
            w[i, o[:k]] = -1 / k
        cur = w[i]
        net.append(float(np.nansum(cur * r)) - FEE * float(np.abs(cur - prev).sum()))
        prev = cur
    return np.asarray(net)


def summarize(name: str, pred: np.ndarray, real: np.ndarray) -> str:
    ic = rank_ics(pred, real)
    ic = ic[np.isfinite(ic)]
    ls = long_short(pred, real)
    sd = ls.std(ddof=1)
    sharpe = ls.mean() / sd * np.sqrt(BARS_YEAR) if sd > 0 else 0.0
    return (
        f"| {name} | {ic.mean():+.4f} | {newey_west_tstat(ic):.2f} | {sharpe:.2f} | "
        f"{ls.mean() * 1e4:+.1f} | {newey_west_tstat(ls):.2f} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "crypto" / "binance")
    ap.add_argument("--preds", type=Path, default=ROOT / "runs" / "kronos" / "kronos_preds.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "kronos_vs_gru.md")
    ap.add_argument("--start", default="2023-01-01")
    a = ap.parse_args()
    panel = Panel(a.root)
    feat = features.build(panel)
    start = bar_index(panel, a.start)
    starts = [max(start, bar_index(panel, f"{y}-01-01")) for y in range(int(a.start[:4]), 2027)]
    starts = sorted({s for s in starts if s < len(panel) - 2})
    end = len(panel) - 2
    preds = {m: forecaster.walk_forward(feat, panel.ret, starts, model=m) for m in ("ridge", "gru")}
    kr = pl.read_parquet(a.preds)
    kp = np.full((len(panel), len(panel.symbols)), np.nan)
    ti = {int(t): i for i, t in enumerate(panel.ts)}
    si = {s: j for j, s in enumerate(panel.symbols)}
    for t, s, v in kr.iter_rows():
        if t in ti and s in si:
            kp[ti[t], si[s]] = v
    last = np.where(np.isfinite(kp).all(axis=1))[0]
    lo, hi = max(start, int(last.min())), min(end, int(last.max()))
    sl = slice(lo, hi + 1)
    real = panel.ret[lo + 1 : hi + 2]
    preds["kronos"] = kp
    rows = [summarize(m, preds[m][sl], real) for m in ("kronos", "ridge", "gru")]
    ic_k = rank_ics(kp[sl], real)
    d0 = datetime.fromtimestamp(panel.ts[lo] / 1000, UTC)
    d1 = datetime.fromtimestamp(panel.ts[hi] / 1000, UTC)
    lines = [
        "# Kronos zero shot against ridge and a GRU",
        "",
        f"Next eight hour bar, 8 USD-M perpetual futures, bars from {d0:%Y-%m-%d} to {d1:%Y-%m-%d}.",
        "Kronos-small is used as released with no training on these data and a 256 bar context.",
        "Ridge and the GRU are refit each January on earlier bars only.",
        f"Long short holds the top 2 and bottom 2 symbols and pays a {FEE * 1e4:.0f} bps fee on turnover.",
        "Funding is not included here. Mean is in bps per bar. t values use Newey-West.",
        "",
        "| model | mean rank IC | IC NW t | long short Sharpe | net bps per bar | net NW t |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        f"Bars scored: {int(np.isfinite(ic_k).sum())}.",
        "",
        "## Reading",
        "",
        "- A rank IC near zero with a small t means no usable ranking signal at this horizon.",
        "- Eight symbols make each cross section tiny so one bar IC is very noisy.",
        "- One sample and one split. Treat the numbers as a test of the idea and not as a trading claim.",
    ]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
