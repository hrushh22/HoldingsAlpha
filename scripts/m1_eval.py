"""Score the M1 predictions on test days and run the taker and maker rules. Writes data/crypto/m1/eval.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.crypto.micro import orderflow as of

M1 = Path(__file__).resolve().parents[1] / "data" / "crypto" / "m1"
SYMBOLS = ("BTCUSDT", "ETHUSDT")
PROB_MODELS = ("ofi_logit", "logit", "hgb", "deeplob", "transformer")
DEEP = ("deeplob", "transformer")
TAKER_BPS, MAKER_BPS = 4.0, 2.0
THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def frame(sym: str, split: str) -> pl.DataFrame:
    days = sorted(pl.read_parquet(M1 / "preds" / f"hgb_{sym}_{split}.parquet")["day"].unique().to_list())
    return pl.concat([pl.read_parquet(M1 / "features" / sym / f"{d}.parquet") for d in days])


def preds(name: str, sym: str, split: str) -> pl.DataFrame | None:
    p = M1 / "preds" / f"{name}_{sym}_{split}.parquet"
    return pl.read_parquet(p).drop("day") if p.exists() else None


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    nz = y != 0
    up = p[:, 2] > p[:, 0]
    ll = -np.log(np.clip(p[np.arange(len(y)), y + 1], 1e-12, None)).mean()
    return {
        "acc_nz": float((up[nz] == (y[nz] > 0)).mean()),
        "logloss": float(ll),
        "n": int(len(y)),
        "n_nz": int(nz.sum()),
    }


def ols_acc(y: np.ndarray, yhat: np.ndarray) -> float:
    nz = y != 0
    return float(((yhat[nz] > 0) == (y[nz] > 0)).mean())


def trade(df: pl.DataFrame, sig: np.ndarray, h: int, thr: float, maker: bool) -> dict[str, float]:
    """Non overlapping trades on a 1 second clock. Returns net and gross bps per trade and per day."""
    ts = df["ts"].to_numpy()
    bid, ask = df["bid"].to_numpy(), df["ask"].to_numpy()
    bid_h, ask_h = df[f"bid_{h}"].to_numpy(), df[f"ask_{h}"].to_numpy()
    tmin = df[f"tmin_{h}"].to_numpy() if maker else bid
    tmax = df[f"tmax_{h}"].to_numpy() if maker else ask
    mid = df["mid"].to_numpy()
    gross, net = [], []
    free_at = -1
    attempts = 0
    for k in np.flatnonzero(np.abs(sig) > thr):
        if ts[k] < free_at:
            continue
        side = 1.0 if sig[k] > 0 else -1.0
        if maker:
            attempts += 1
            entry = bid[k] if side > 0 else ask[k]
            filled = tmin[k] < entry if side > 0 else tmax[k] > entry
            free_at = ts[k] + h * 1000
            if not filled:
                continue
            fee = MAKER_BPS + TAKER_BPS
        else:
            entry = ask[k] if side > 0 else bid[k]
            fee = 2 * TAKER_BPS
            free_at = ts[k] + h * 1000
        exit_ = bid_h[k] if side > 0 else ask_h[k]
        g = side * (exit_ - entry) / mid[k] * 1e4
        gross.append(g)
        net.append(g - fee)
    n_days = (df["ts"].cast(pl.Int64) // 86_400_000).n_unique()
    out = {"trades": len(net), "gross_bps": float(np.mean(gross)) if gross else 0.0,
           "net_bps": float(np.mean(net)) if net else 0.0, "net_bps_per_day": float(np.sum(net) / n_days)}  # fmt: skip
    if maker:
        out["fill_rate"] = len(net) / attempts if attempts else 0.0
    return out


def main() -> None:
    res: dict[str, object] = {"days": {}, "metrics": [], "trading": [], "m1b": [], "paired": []}
    for sym in SYMBOLS:
        base = {s: frame(sym, s) for s in ("val", "test")}
        joined: dict[str, dict[str, pl.DataFrame]] = {"val": {}, "test": {}}
        for split in ("val", "test"):
            for name in PROB_MODELS:
                p = preds(name, sym, split)
                if p is not None:
                    joined[split][name] = base[split].join(p, on="ts", how="inner")
        anchors = set(joined["test"]["deeplob"]["ts"].to_list()) if "deeplob" in joined["test"] else None
        for h in of.HORIZONS_S:
            ols = preds("ofi_ols", sym, "test")
            if ols is not None:
                d = base["test"].join(ols, on="ts")
                res["metrics"].append(
                    {
                        "sym": sym,
                        "h": h,
                        "model": "ofi_ols",
                        "grid": "1s",
                        "acc_nz": ols_acc(d[f"y_{h}"].to_numpy(), d[f"yhat_{h}"].to_numpy()),
                    }
                )
            for name, d in joined["test"].items():
                p = d.select(f"pd_{h}", f"pz_{h}", f"pu_{h}").to_numpy()
                row = {"sym": sym, "h": h, "model": name, "grid": "5s" if name in DEEP else "1s"}
                row.update(scores(d[f"y_{h}"].to_numpy(), p))
                vd = joined["val"][name]
                row["val_acc_nz"] = scores(
                    vd[f"y_{h}"].to_numpy(), vd.select(f"pd_{h}", f"pz_{h}", f"pu_{h}").to_numpy()
                )["acc_nz"]
                res["metrics"].append(row)
                if anchors is not None and name not in DEEP:
                    da = d.filter(pl.col("ts").is_in(list(anchors)))
                    r2 = {"sym": sym, "h": h, "model": name, "grid": "5s"}
                    r2.update(scores(da[f"y_{h}"].to_numpy(), da.select(f"pd_{h}", f"pz_{h}", f"pu_{h}").to_numpy()))
                    res["m1b"].append(r2)
            # day level paired comparison of each deep model with the linear order flow model on the same anchors
            if anchors is not None and "ofi_logit" in joined["test"]:
                lin = joined["test"]["ofi_logit"].filter(pl.col("ts").is_in(list(anchors)))
                for name in DEEP:
                    if name not in joined["test"]:
                        continue
                    pair = joined["test"][name].select("ts", f"y_{h}", *[f"{c}_{h}" for c in ("pd", "pz", "pu")])
                    pair = pair.join(
                        lin.select("ts", *[pl.col(f"{c}_{h}").alias(f"l{c}_{h}") for c in ("pd", "pz", "pu")]), on="ts"
                    )
                    y = pair[f"y_{h}"].to_numpy() + 1
                    pd_ = pair.select(f"pd_{h}", f"pz_{h}", f"pu_{h}").to_numpy()
                    pl_ = pair.select(f"lpd_{h}", f"lpz_{h}", f"lpu_{h}").to_numpy()
                    rows = np.arange(len(y))
                    diff = -np.log(np.clip(pd_[rows, y], 1e-12, None)) + np.log(np.clip(pl_[rows, y], 1e-12, None))
                    day = (pair["ts"].to_numpy() // 86_400_000).astype(np.int64)
                    per_day = np.array([diff[day == d].mean() for d in np.unique(day)])
                    t = per_day.mean() / (per_day.std(ddof=1) / np.sqrt(len(per_day)))
                    better = int((per_day < 0).sum())
                    res["paired"].append(
                        {"sym": sym, "h": h, "model": name, "mean_diff": float(per_day.mean()), "t": float(t)}
                        | {"days_better": better, "days": len(per_day)}
                    )
            # trading on the 1 second grid with the tabular model that has the best validation log loss
            for maker in (False, True):
                if maker and h == 1:  # no trade through window stored at 1 second
                    continue
                cands = [m for m in ("ofi_logit", "logit", "hgb") if m in joined["val"]]
                if not cands:
                    continue
                vll = {
                    m: scores(
                        joined["val"][m][f"y_{h}"].to_numpy(),
                        joined["val"][m].select(f"pd_{h}", f"pz_{h}", f"pu_{h}").to_numpy(),
                    )["logloss"]
                    for m in cands
                }
                m = min(vll, key=vll.__getitem__)
                sig = {s: (joined[s][m][f"pu_{h}"] - joined[s][m][f"pd_{h}"]).to_numpy() for s in ("val", "test")}
                val_runs = {t: trade(joined["val"][m], sig["val"], h, t, maker) for t in THRESHOLDS}
                ok = {t: r for t, r in val_runs.items() if r["trades"] >= 20}
                thr = max(ok, key=lambda t: ok[t]["net_bps_per_day"]) if ok else THRESHOLDS[0]
                test = trade(joined["test"][m], sig["test"], h, thr, maker)
                best_gross = max((trade(joined["test"][m], sig["test"], h, t, maker) for t in THRESHOLDS),
                                 key=lambda r: r["gross_bps"] if r["trades"] >= 20 else -1e9)  # fmt: skip
                res["trading"].append(
                    {
                        "sym": sym,
                        "h": h,
                        "maker": maker,
                        "model": m,
                        "thr": thr,
                        "test": test,
                        "test_best_gross_any_thr": best_gross,
                    }
                )
        res["days"][sym] = {s: sorted(set((base[s]["ts"].cast(pl.Int64) // 86_400_000).to_list())) for s in base}
    (M1 / "eval.json").write_text(json.dumps(res, indent=1))
    for r in res["metrics"]:
        print(r)
    for r in res["m1b"]:
        print("m1b", r)
    for r in res["paired"]:
        print("paired", r)
    for r in res["trading"]:
        print("trade", r)


if __name__ == "__main__":
    main()
