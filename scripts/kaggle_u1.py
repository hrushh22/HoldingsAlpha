"""Publish the data as a private Kaggle dataset and run the U1 study as a private GPU kernel.

    python scripts/kaggle_u1.py data      # create or update the private dataset from data/warehouse
    python scripts/kaggle_u1.py run       # push the kernel at the current pushed commit
    python scripts/kaggle_u1.py status | fetch

Needs the Kaggle CLI and its token in the environment. No credential is sent to the kernel.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/hrushh22/HoldingsAlpha.git"
USER = os.environ.get("KAGGLE_USER", "")  # your Kaggle username, set in the environment
if not USER:
    raise SystemExit("set KAGGLE_USER to your Kaggle username")
DATASET = "holdingsalpha-data"
KERNEL = "holdingsalpha-u1"
WORK = Path(os.environ.get("HOLDINGSALPHA_JOBS", ROOT / "runs" / "jobs"))

TEMPLATE = """\
import os, subprocess, sys
from pathlib import Path

def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

src = Path("/kaggle/temp/holdingsalpha")
sh("git", "clone", "-q", {repo!r}, str(src))
sh("git", "-C", str(src), "checkout", "-q", {commit!r})
sh(sys.executable, "-m", "pip", "install", "-q", "polars", "pyarrow")
os.environ["PYTHONPATH"] = str(src / "src")
data = next(Path("/kaggle/input").glob("**/monthly_panel.parquet")).parent
sh(sys.executable, str(src / "train" / "u1_run.py"), "--data", str(data), "--out", "/kaggle/working",
   "--sizes", {sizes!r}, "--seeds", {seeds!r}, "--pre-steps", {pre!r}, "--ft-steps", {ft!r}, "--hours", {hours!r})
"""


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def push_data() -> None:
    folder = WORK / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("monthly_panel.parquet", "finetune_frame.parquet"):
        shutil.copy(ROOT / "data" / "warehouse" / name, folder / name)
    meta = {"title": DATASET, "id": f"{USER}/{DATASET}", "licenses": [{"name": "CC0-1.0"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = subprocess.run(["kaggle", "datasets", "status", f"{USER}/{DATASET}"], capture_output=True).returncode == 0
    cmd = (
        ["kaggle", "datasets", "version", "-p", str(folder), "-m", "update"]
        if exists
        else ["kaggle", "datasets", "create", "-p", str(folder)]
    )
    subprocess.run(cmd, check=True)


def push_kernel(sizes: str, seeds: int, pre: int, ft: int, hours: float) -> None:
    commit = git("rev-parse", "HEAD")
    if git("branch", "-r", "--contains", commit) == "":
        sys.exit("HEAD is not pushed yet: the kernel clones the public repository")
    folder = WORK / KERNEL
    folder.mkdir(parents=True, exist_ok=True)
    code = TEMPLATE.format(
        repo=REPO_URL, commit=commit, sizes=sizes, seeds=str(seeds), pre=str(pre), ft=str(ft), hours=str(hours)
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
    print(f"{KERNEL} at {commit[:7]}")
    subprocess.run(
        [
            "kaggle",
            "kernels",
            "push",
            "-p",
            str(folder),
            "--accelerator",
            "NvidiaTeslaT4",
            "--timeout",
            str(int(11 * 3600)),
        ],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["data", "run", "status", "fetch"])
    ap.add_argument("--sizes", default="32,64,128,256")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--pre-steps", type=int, default=2500)
    ap.add_argument("--ft-steps", type=int, default=120)
    ap.add_argument("--hours", type=float, default=9.0)
    ap.add_argument("--dest", type=Path, default=ROOT / "runs" / "kaggle")
    a = ap.parse_args()
    if a.action == "data":
        push_data()
    elif a.action == "run":
        push_kernel(a.sizes, a.seeds, a.pre_steps, a.ft_steps, a.hours)
    elif a.action == "status":
        subprocess.run(["kaggle", "kernels", "status", f"{USER}/{KERNEL}"])
    else:
        a.dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "kernels", "output", f"{USER}/{KERNEL}", "-p", str(a.dest)], check=True)


if __name__ == "__main__":
    main()
