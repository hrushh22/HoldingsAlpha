"""U1: pretrained cross-sectional transformer, scaling study and attention ablation.

Pretrains on monthly price features of 2010 to 2019, then fine-tunes walk-forward on the holdings frame.
Four variants per size: scratch or pretrained with or without cross-stock attention.

    python train/u1_run.py --data DIR --out DIR --sizes 32,64,128,256 --seeds 2
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import torch

from holdingsalpha.dl.model import CrossSectionNet
from holdingsalpha.dl.pipeline import make_periods, predict, rank_ic, train

PRICE = ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "maxret_1m", "log_dvol"]
HOLD = ["breadth_change", "conviction_net_buying", "n_holders", "hhi", "log_held"]
SHAPES = {32: (2, 4), 64: (2, 4), 128: (4, 8), 256: (4, 8)}
PRETRAIN_END = date(2019, 9, 30)


def build(size: int, attention: bool) -> CrossSectionNet:
    layers, heads = SHAPES[size]
    return CrossSectionNet(len(PRICE), len(HOLD), size, layers, heads, attention=attention, dropout=0.1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sizes", default="32,64,128,256")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--pre-steps", type=int, default=2500)
    ap.add_argument("--ft-steps", type=int, default=120)
    ap.add_argument("--min-train", type=int, default=8)
    ap.add_argument("--embargo", type=int, default=2)
    ap.add_argument("--hours", type=float, default=9.0)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    print("device", device, flush=True)

    monthly = pl.read_parquet(a.data / "monthly_panel.parquet")
    pre = monthly.filter((pl.col("month_end") <= PRETRAIN_END) & pl.col("ret_next").is_not_null())
    pre = pre.filter(pl.col("ret_next").is_finite())
    months = pre["month_end"].unique().sort().to_list()
    val_months = set(months[-6:])
    pre_periods = make_periods(pre, PRICE, [], "ret_next", "month_end")
    pre_train = [v for k, v in pre_periods.items() if k not in val_months]
    pre_val = [v for k, v in pre_periods.items() if k in val_months]
    print("pretrain months", len(pre_train), "val", len(pre_val), flush=True)

    ft = pl.read_parquet(a.data / "finetune_frame.parquet").filter(pl.col("target").is_finite())
    ft = ft.with_columns(pl.col("target").rank("average").over("period").alias("_r"))
    periods = make_periods(ft, PRICE, HOLD, "target", "period")
    keys = sorted(periods)
    tickers = {k: g["ticker"].to_numpy() for (k,), g in ft.group_by("period")}
    raw = {k: g["target"].to_numpy() for (k,), g in ft.group_by("period")}
    print("finetune periods", len(keys), flush=True)

    sizes = [int(s) for s in a.sizes.split(",")]
    meta: dict[str, object] = {"device": device, "pretrain": {}}
    states: dict[tuple[int, bool], dict[str, torch.Tensor]] = {}
    for size in sizes:
        for attention in (True, False):
            net = build(size, attention)
            hist = train(net, pre_train, a.pre_steps, 1e-3, batch_periods=8, n_stocks=1024, device=device)
            ics = [rank_ic(predict(net, p, device=device), p[2]) for p in pre_val]
            states[(size, attention)] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            meta["pretrain"][f"{size}_{'attn' if attention else 'mlp'}"] = {  # type: ignore[index]
                "params": net.n_parameters(),
                "val_ic": float(np.mean(ics)),
                "final_loss": hist[-1],
                "minutes": round((time.time() - t0) / 60, 1),
            }
            print(
                "pretrained", size, attention, meta["pretrain"][f"{size}_{'attn' if attention else 'mlp'}"], flush=True
            )  # type: ignore[index]
    (a.out / "pretrain.json").write_text(json.dumps(meta, indent=1))

    rows: list[dict[str, object]] = []
    preds: dict[tuple[int, str], dict[object, np.ndarray]] = {}
    for i in range(a.min_train + a.embargo, len(keys)):
        if time.time() - t0 > a.hours * 3600:
            print("time cap reached", flush=True)
            break
        train_p = [periods[k] for k in keys[: i - a.embargo + 1]]
        test_p = periods[keys[i]]
        for size in sizes:
            for attention in (True, False):
                for pretrained in (False, True):
                    name = f"{'pre' if pretrained else 'scratch'}_{'attn' if attention else 'mlp'}"
                    seed_preds = []
                    for seed in range(a.seeds):
                        net = build(size, attention)
                        if pretrained:
                            net.load_state_dict(states[(size, attention)])
                        train(net, train_p, a.ft_steps, 3e-4 if pretrained else 1e-3, seed=seed, device=device)
                        seed_preds.append(predict(net, test_p, seed=seed, device=device))
                    p = np.mean(seed_preds, axis=0)
                    preds.setdefault((size, name), {})[keys[i]] = p
                    rows.append({"period": str(keys[i]), "size": size, "variant": name, "ic": rank_ic(p, test_p[2])})
        print("fold", keys[i], round((time.time() - t0) / 60, 1), "min", flush=True)
        pl.DataFrame(rows).write_csv(a.out / "fold_ic.csv")

    tests = sorted({r["period"] for r in rows})
    frames = []
    for k in keys:
        if str(k) not in tests:
            continue
        cols: dict[str, object] = {"ticker": tickers[k], "period": [k] * len(tickers[k]), "target": raw[k]}
        for (size, name), by_period in preds.items():
            cols[f"pred_{name}_{size}"] = by_period[k]
        frames.append(pl.DataFrame(cols))
    pl.concat(frames).write_parquet(a.out / "u1_preds.parquet")
    print("done", round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
