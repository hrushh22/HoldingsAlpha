"""Fit the M1 tabular models per symbol and horizon and store validation and test probabilities.

Models: ofi_ols (OLS of the mid change on order flow), ofi_logit (multinomial logit on order flow and
queue imbalance), logit (all features), hgb (histogram gradient boosting, iterations chosen on validation).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from holdingsalpha.crypto.micro import orderflow as of
from holdingsalpha.crypto.perps.binance_files import DEFAULT_DIR

M1 = DEFAULT_DIR.parent / "m1"
SYMBOLS = ("BTCUSDT", "ETHUSDT")
OFI = [f"ofi_{w}" for w in of.WINDOWS_MS]
BASE = ["spread_bps", "qi", "log_depth", "micro_bps", "age_ms"]
WIN = [f"{k}_{w}" for w in of.WINDOWS_MS for k in ("ofi", "nev", "ret", "tsv", "ntr")]
ALL = BASE + WIN
HEAVY = [c for c in ALL if c.startswith(("ofi_", "tsv_", "nev_", "ntr_"))] + ["age_ms"]


def days() -> list[str]:
    a = {p.stem for p in (M1 / "features" / "BTCUSDT").glob("*.parquet")}
    b = {p.stem for p in (M1 / "features" / "ETHUSDT").glob("*.parquet")}
    return sorted(a & b)


def load(sym: str, ds: list[str]) -> pl.DataFrame:
    frames = [pl.read_parquet(M1 / "features" / sym / f"{d}.parquet").with_columns(pl.lit(d).alias("day")) for d in ds]
    df = pl.concat(frames)
    # signed log for heavy tailed counts and flows
    return df.with_columns([(pl.col(c).sign() * pl.col(c).abs().log1p()).alias(c) for c in HEAVY])


def proba3(model: object, x: np.ndarray) -> np.ndarray:
    p = model.predict_proba(x)  # type: ignore[attr-defined]
    classes = list(model.classes_)  # type: ignore[attr-defined]
    out = np.full((len(x), 3), 1e-6)
    for j, c in enumerate(classes):
        out[:, int(c) + 1] = p[:, j]
    return out / out.sum(1, keepdims=True)


def main() -> None:
    ds = days()
    tr, va, te = of.split_days(ds)
    print("days", len(ds), tr[0], tr[-1], va[0], va[-1], te[0], te[-1], flush=True)
    out_dir = M1 / "preds"
    out_dir.mkdir(exist_ok=True)
    only = sys.argv[1:] or ["ofi_ols", "ofi_logit", "logit", "hgb"]
    for sym in SYMBOLS:
        dtr, dva, dte = load(sym, tr), load(sym, va), load(sym, te)
        for name in only:
            rows: dict[str, pl.DataFrame] = {s: d.select("ts", "day") for s, d in (("val", dva), ("test", dte))}
            for h in of.HORIZONS_S:
                t0 = time.time()
                y = dtr[f"y_{h}"].to_numpy()
                if name == "ofi_ols":
                    m = make_pipeline(StandardScaler(), LinearRegression()).fit(
                        dtr.select(OFI).to_numpy(), dtr[f"dm_{h}"]
                    )
                    for s, d in (("val", dva), ("test", dte)):
                        rows[s] = rows[s].with_columns(pl.Series(f"yhat_{h}", m.predict(d.select(OFI).to_numpy())))
                    print(sym, name, h, f"{time.time() - t0:.0f}s", flush=True)
                    continue
                cols = OFI + ["qi"] if name == "ofi_logit" else ALL
                xtr = dtr.select(cols).to_numpy()
                if name == "hgb":
                    m = HistGradientBoostingClassifier(
                        max_iter=300, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200,
                        early_stopping=False, random_state=0,
                    ).fit(xtr, y)  # fmt: skip
                    xva = dva.select(cols).to_numpy()
                    yva = dva[f"y_{h}"].to_numpy()
                    losses = [log_loss(yva, p, labels=m.classes_) for p in m.staged_predict_proba(xva)]
                    best = int(np.argmin(losses)) + 1
                    m.set_params(max_iter=best, warm_start=False).fit(xtr, y)
                    info = f"iters {best}"
                else:
                    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(xtr, y)
                    info = ""
                for s, d in (("val", dva), ("test", dte)):
                    p = proba3(m, d.select(cols).to_numpy())
                    rows[s] = rows[s].with_columns(
                        pl.Series(f"pd_{h}", p[:, 0]), pl.Series(f"pz_{h}", p[:, 1]), pl.Series(f"pu_{h}", p[:, 2])
                    )
                print(sym, name, h, info, f"{time.time() - t0:.0f}s", flush=True)
            for s, r in rows.items():
                r.write_parquet(out_dir / f"{name}_{sym}_{s}.parquet")


if __name__ == "__main__":
    main()
