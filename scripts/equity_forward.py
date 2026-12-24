"""U5: frozen out-of-sample predictions for the equity holdings model and their later scoring.

predict: fit on every labelled quarter and write scores for each newer feature quarter that has no label yet.
score:   for frozen quarters whose label has become available compute the rank information coefficient.

    python scripts/equity_forward.py predict
    python scripts/equity_forward.py score
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_study_frame import load_prices, quarterly_vol  # noqa: E402

from holdingsalpha.features.returns import add_returns, quarter_end_prices, quarter_index  # noqa: E402
from holdingsalpha.models import default_models, prepare  # noqa: E402

WH = Path("data/warehouse")
PRICES = Path("data/raw/prices_hf")
OUT = Path("forward/equity")
FEATURES = ["breadth_change", "conviction_net_buying", "n_holders", "hhi", "log_held", "mom", "rev", "vol"]
VERSION = "equity-ridge-mlp-v1"


def build(min_funds_period: date | None) -> tuple[pl.DataFrame, pl.DataFrame]:
    feats = pl.read_parquet(WH / "features.parquet")
    cmap = pl.read_parquet(PRICES / "cusip_ticker.parquet").select("cusip", "ticker")
    feats = feats.join(cmap, on="cusip", how="inner").with_columns(quarter_index("period").alias("qi"))
    prices = load_prices(PRICES)
    ends = [pl.Series([date(y, m, 1)]).dt.month_end()[0] for y in range(2018, 2028) for m in (3, 6, 9, 12)]
    rets = add_returns(quarter_end_prices(prices, ends))
    vol = quarterly_vol(prices, ends)
    df = (
        feats.join(rets, on=["ticker", "qi"], how="inner")
        .join(vol, on=["ticker", "period"], how="left")
        .with_columns(pl.col("held_value").log().alias("log_held"))
        .filter(pl.col("log_held").is_finite())
        .unique(subset=["ticker", "period"], keep="first")
        .drop_nulls(["rev", "mom", "vol"])
    )
    labelled = df.drop_nulls("target").filter(pl.col("target").abs() < 3.0)
    fresh = df.filter(pl.col("target").is_null())
    if min_funds_period is not None:
        fresh = fresh.filter(pl.col("period") >= min_funds_period)
    return labelled, fresh


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def predict() -> None:
    labelled, fresh = build(None)
    last = labelled["period"].max()
    fresh = fresh.filter(pl.col("period") > last)
    if fresh.is_empty():
        print("no unlabelled quarters")
        return
    allrows = pl.concat(
        [
            labelled.select(*FEATURES, "period", "ticker", "target"),
            fresh.select(*FEATURES, "period", "ticker", "target"),
        ],
        how="vertical_relaxed",
    )
    prep = prepare(allrows, FEATURES)
    train = prep.filter(pl.col("period") <= last)
    models = default_models(0)
    x = train.select(FEATURES).to_numpy()
    y = train["rank_target"].to_numpy()
    fitted = {n: models[n]().fit(x, y) for n in ("ridge", "mlp")}
    ledger = OUT / "ledger.csv"
    seen = {r["period"] for r in read_csv(ledger)}
    for period in sorted(fresh["period"].unique().to_list()):
        key = str(period)
        if key in seen:
            continue
        t = prep.filter(pl.col("period") == period)
        xt = t.select(FEATURES).to_numpy()
        preds = {n: m.predict(xt) for n, m in fitted.items()}
        rk = lambda v: stats.rankdata(v) / len(v)  # noqa: E731
        score = (rk(preds["ridge"]) + rk(preds["mlp"])) / 2.0
        rows = sorted(zip(t["ticker"].to_list(), score.tolist(), strict=True))
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"pred_{key}.csv"
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["ticker", "score"])
            w.writerows([[tk, f"{sc:.6f}"] for tk, sc in rows])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        new = not ledger.exists()
        with ledger.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["period", "file", "sha256", "made_at", "model", "n", "trained_through"])
            w.writerow([key, path.name, digest, int(time.time()), VERSION, len(rows), str(last)])
        print("froze", key, len(rows), digest[:12])


def score() -> None:
    labelled, _ = build(None)
    ledger = read_csv(OUT / "ledger.csv")
    done = {r["period"] for r in read_csv(OUT / "scores.csv")}
    lab = labelled.select("ticker", "period", "target")
    new = not (OUT / "scores.csv").exists()
    for r in ledger:
        if r["period"] in done:
            continue
        path = OUT / r["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise SystemExit(f"hash mismatch for {path}")
        pred = pl.read_csv(path).with_columns(pl.lit(date.fromisoformat(r["period"])).alias("period"))
        j = pred.join(lab, on=["ticker", "period"], how="inner")
        if j.height < 500:
            print("not yet", r["period"], j.height)
            continue
        ic = float(stats.spearmanr(j["score"], j["target"]).statistic)
        with (OUT / "scores.csv").open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["period", "n", "rank_ic"])
                new = False
            w.writerow([r["period"], j.height, f"{ic:.5f}"])
        print("scored", r["period"], j.height, f"{ic:+.4f}")
    _ = np


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["predict", "score"])
    args = ap.parse_args()
    predict() if args.mode == "predict" else score()
