"""Zero shot Kronos-small next bar forecasts on eight hour perpetual futures bars.

For each symbol and each bar from the start date the last CONTEXT bars are fed to Kronos and the next bar
close is predicted. Output is a parquet of ts (open time of the last context bar), symbol and pred_return.

    python train/kronos_run.py --bars bars_8h.parquet --kronos DIR --out DIR
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

CONTEXT = 256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bars", type=Path, required=True)
    ap.add_argument("--kronos", type=Path, required=True, help="clone of github.com/shiyu-coder/Kronos")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hours", type=float, default=1.5, help="stop early after this wall time")
    a = ap.parse_args()
    sys.path.insert(0, str(a.kronos))
    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    pred = KronosPredictor(model, tok, device=device, max_context=CONTEXT)

    bars = pl.read_parquet(a.bars).sort("symbol", "ts")
    t_start = int(datetime.fromisoformat(a.start).replace(tzinfo=UTC).timestamp() * 1000)
    cols = ["open", "high", "low", "close", "volume", "amount"]
    jobs = []  # (ts, symbol, frame, x_ts, y_ts, last_close)
    for (sym,), g in bars.group_by("symbol", maintain_order=True):
        ts = g["ts"].to_numpy()
        arr = g.select(cols).to_numpy()
        stamps = pd.to_datetime(ts, unit="ms")
        gap = np.diff(ts) != 8 * 3600 * 1000
        for i in range(CONTEXT - 1, len(ts) - 1, a.stride):
            if ts[i] < t_start or gap[i - CONTEXT + 1 : i + 1].any():
                continue
            lo = i - CONTEXT + 1
            df = pd.DataFrame(arr[lo : i + 1], columns=cols)
            jobs.append(
                (int(ts[i]), sym, df, pd.Series(stamps[lo : i + 1]), pd.Series(stamps[i + 1 : i + 2]), arr[i, 3])
            )
    jobs.sort(key=lambda j: j[0])
    print("jobs", len(jobs), flush=True)

    rows = []
    t0 = time.time()
    for k in range(0, len(jobs), a.batch):
        b = jobs[k : k + a.batch]
        out = pred.predict_batch(
            [j[2] for j in b], [j[3] for j in b], [j[4] for j in b],
            pred_len=1, T=1.0, top_p=0.9, sample_count=1, verbose=False,
        )  # fmt: skip
        rows += [(j[0], j[1], float(o["close"].iloc[0] / j[5] - 1)) for j, o in zip(b, out, strict=True)]
        if (k // a.batch) % 20 == 0:
            print(f"{k + len(b)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > a.hours * 3600:
            print("time budget reached, stopping early", flush=True)
            break
    a.out.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows, schema=["ts", "symbol", "pred_return"], orient="row")
    df.write_parquet(a.out / "kronos_preds.parquet")
    print("wrote", len(df), "rows", flush=True)


if __name__ == "__main__":
    main()
