"""Train the V1 deep volatility models walk forward and write forecasts.

    python scripts/train_vol_deep.py                      # all models, 3 seeds, real data
    python scripts/train_vol_deep.py --synthetic --folds 1 --models lstm --seeds 0 --epochs 2
    python scripts/train_vol_deep.py --time-only          # time one fold of each model with one short epoch

Writes data/warehouse/vol_forecasts/{model}.parquet and runs/vol_deep/meta.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from holdingsalpha.vol import deep  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "warehouse" / "rv_hourly.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "warehouse" / "vol_forecasts")
    ap.add_argument("--meta", type=Path, default=ROOT / "runs" / "vol_deep" / "meta.json")
    ap.add_argument("--models", default=",".join(deep.MODELS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--time-only", action="store_true")
    a = ap.parse_args()

    panel = deep.simulate(tuple(f"S{i}" for i in range(8))) if a.synthetic else deep.load_panel(a.data)
    device = deep.pick_device(a.device)
    models = tuple(a.models.split(","))
    print(f"{len(panel.symbols)} symbols, {len(panel.ts)} hours, device {device}", flush=True)
    if a.time_only:
        cfg = deep.Config(max_epochs=1, steps_per_epoch=50, models=models)
        fd = deep.FoldData(panel, deep.year_ms(cfg.test_start_year), device)
        for kind in models:
            t0 = time.time()
            _, info = deep.fit_one(kind, panel, fd, 0, cfg, log=False)
            per_step = (time.time() - t0) / cfg.steps_per_epoch
            print(f"{kind}: {per_step * 1000:.0f} ms per step incl. val, n_train {info['n_train']}", flush=True)
        return
    cfg = deep.Config(
        max_epochs=a.epochs,
        steps_per_epoch=a.steps,
        seeds=tuple(int(s) for s in a.seeds.split(",")),
        models=models,
    )
    deep.run(panel, a.out, a.meta, cfg, device, max_folds=a.folds)


if __name__ == "__main__":
    main()
