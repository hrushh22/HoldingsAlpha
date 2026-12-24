"""Kaggle kernel entry for the V1 deep models.

The private dataset holds deep.py and rv_hourly.parquet side by side. deep.py
only needs numpy, pyarrow and torch, all present on the Kaggle image, so the
repository is neither cloned nor installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ARGS = {"models": "lstm,tcn,patchtst,s4d", "seeds": "0,1,2", "epochs": 40, "steps": 250}


def main() -> None:
    data = next(Path("/kaggle/input").glob("**/rv_hourly.parquet"))
    src = next(Path("/kaggle/input").glob("**/deep.py")).parent
    sys.path.insert(0, str(src))
    import deep  # type: ignore[import-not-found]

    out = Path("/kaggle/working")
    panel = deep.load_panel(data)
    device = deep.pick_device("auto")
    print(f"{len(panel.symbols)} symbols, {len(panel.ts)} hours, device {device}", flush=True)
    cfg = deep.Config(
        max_epochs=int(ARGS["epochs"]),
        steps_per_epoch=int(ARGS["steps"]),
        seeds=tuple(int(s) for s in str(ARGS["seeds"]).split(",")),
        models=tuple(str(ARGS["models"]).split(",")),
    )
    deep.run(panel, out / "vol_forecasts", out / "meta.json", cfg, device)


if __name__ == "__main__":
    main()
