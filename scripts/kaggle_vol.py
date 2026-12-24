"""Run the V1 deep models as a private Kaggle GPU kernel without pushing the repository.

    python scripts/kaggle_vol.py data      # upload deep.py and rv_hourly.parquet as a private dataset
    python scripts/kaggle_vol.py run       # push the kernel (T4, internet on)
    python scripts/kaggle_vol.py status | fetch

Needs the Kaggle CLI and its token in the environment. No credential is sent to the kernel.
fetch copies forecasts to data/warehouse/vol_forecasts and meta.json to runs/vol_deep.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("KAGGLE_USER", "")  # your Kaggle username, set in the environment
if not USER:
    raise SystemExit("set KAGGLE_USER to your Kaggle username")
DATASET = "holdingsalpha-vol"
KERNEL = "holdingsalpha-vol-deep"
WORK = Path(os.environ.get("HOLDINGSALPHA_JOBS", ROOT / "runs" / "jobs"))


def push_data() -> None:
    folder = WORK / DATASET
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "src" / "holdingsalpha" / "vol" / "deep.py", folder / "deep.py")
    shutil.copy(ROOT / "data" / "warehouse" / "rv_hourly.parquet", folder / "rv_hourly.parquet")
    meta = {"title": DATASET, "id": f"{USER}/{DATASET}", "licenses": [{"name": "CC0-1.0"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = subprocess.run(["kaggle", "datasets", "status", f"{USER}/{DATASET}"], capture_output=True).returncode == 0
    cmd = (
        ["kaggle", "datasets", "version", "-p", str(folder), "-m", "update"]
        if exists
        else ["kaggle", "datasets", "create", "-p", str(folder)]
    )
    subprocess.run(cmd, check=True)


def push_kernel(models: str, seeds: str, epochs: int, steps: int) -> None:
    folder = WORK / KERNEL
    folder.mkdir(parents=True, exist_ok=True)
    code = (ROOT / "train" / "vol_deep_kaggle.py").read_text()
    args = {"models": models, "seeds": seeds, "epochs": epochs, "steps": steps}
    code = code.replace(
        'ARGS = {"models": "lstm,tcn,patchtst,s4d", "seeds": "0,1,2", "epochs": 40, "steps": 250}',
        f"ARGS = {args!r}",
    )
    (folder / "job.py").write_text(code)
    meta = {
        "id": f"{USER}/{KERNEL}",
        "title": KERNEL,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{USER}/{DATASET}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "--timeout", str(11 * 3600)],
        check=True,
    )


def fetch(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", f"{USER}/{KERNEL}", "-p", str(dest)], check=True)
    fc = ROOT / "data" / "warehouse" / "vol_forecasts"
    fc.mkdir(parents=True, exist_ok=True)
    for p in dest.glob("**/vol_forecasts/*.parquet"):
        shutil.copy(p, fc / p.name)
    meta = next(dest.glob("**/meta.json"), None)
    if meta is not None:
        (ROOT / "runs" / "vol_deep").mkdir(parents=True, exist_ok=True)
        shutil.copy(meta, ROOT / "runs" / "vol_deep" / "meta.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["data", "run", "status", "fetch"])
    ap.add_argument("--models", default="lstm,tcn,patchtst,s4d")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--dest", type=Path, default=ROOT / "runs" / "vol_deep" / "kaggle")
    a = ap.parse_args()
    if a.action == "data":
        push_data()
    elif a.action == "run":
        push_kernel(a.models, a.seeds, a.epochs, a.steps)
    elif a.action == "status":
        subprocess.run(["kaggle", "kernels", "status", f"{USER}/{KERNEL}"])
    else:
        fetch(a.dest)


if __name__ == "__main__":
    main()
