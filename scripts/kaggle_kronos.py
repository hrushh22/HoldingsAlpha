"""Run the zero shot Kronos study as a private Kaggle GPU kernel.

    python scripts/kaggle_kronos.py data     # private dataset from data/warehouse/bars_8h.parquet
    python scripts/kaggle_kronos.py run      # push the kernel at the current pushed commit
    python scripts/kaggle_kronos.py status | fetch

Needs the Kaggle CLI and its token in the environment. Only a Hugging Face read token is optional.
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
KRONOS_URL = "https://github.com/shiyu-coder/Kronos.git"
KRONOS_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
USER = os.environ.get("KAGGLE_USER", "")  # your Kaggle username, set in the environment
if not USER:
    raise SystemExit("set KAGGLE_USER to your Kaggle username")
DATASET = "holdingsalpha-bars"
KERNEL = "holdingsalpha-kronos"
WORK = Path(os.environ.get("HOLDINGSALPHA_JOBS", ROOT / "runs" / "jobs"))

TEMPLATE = """\
import os, subprocess, sys
from pathlib import Path

def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

src = Path("/kaggle/temp/holdingsalpha")
kr = Path("/kaggle/temp/kronos")
sh("git", "clone", "-q", {repo!r}, str(src))
sh("git", "-C", str(src), "checkout", "-q", {commit!r})
sh("git", "clone", "-q", {kronos!r}, str(kr))
sh("git", "-C", str(kr), "checkout", "-q", {kcommit!r})
sh(sys.executable, "-m", "pip", "install", "-q", "polars", "pyarrow", "einops", "safetensors", "huggingface_hub")
bars = next(Path("/kaggle/input").glob("**/bars_8h.parquet"))
sh(sys.executable, str(src / "train" / "kronos_run.py"), "--bars", str(bars), "--kronos", str(kr),
   "--out", "/kaggle/working", "--hours", {hours!r})
"""


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def push_data() -> None:
    folder = WORK / "dataset_bars"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "data" / "warehouse" / "bars_8h.parquet", folder / "bars_8h.parquet")
    meta = {"title": DATASET, "id": f"{USER}/{DATASET}", "licenses": [{"name": "CC0-1.0"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = subprocess.run(["kaggle", "datasets", "status", f"{USER}/{DATASET}"], capture_output=True).returncode == 0
    cmd = (
        ["kaggle", "datasets", "version", "-p", str(folder), "-m", "update"]
        if exists
        else ["kaggle", "datasets", "create", "-p", str(folder)]
    )
    subprocess.run(cmd, check=True)


def push_kernel(hours: float) -> None:
    commit = git("rev-parse", "HEAD")
    if git("branch", "-r", "--contains", commit) == "":
        sys.exit("HEAD is not pushed yet: the kernel clones the public repository")
    if "train/kronos_run.py" not in git("ls-tree", "-r", "--name-only", commit):
        sys.exit("train/kronos_run.py is not committed at HEAD")
    folder = WORK / KERNEL
    folder.mkdir(parents=True, exist_ok=True)
    code = TEMPLATE.format(repo=REPO_URL, commit=commit, kronos=KRONOS_URL, kcommit=KRONOS_COMMIT, hours=str(hours))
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
        ["kaggle", "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "--timeout", str(3 * 3600)],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["data", "run", "status", "fetch"])
    ap.add_argument("--hours", type=float, default=1.5)
    ap.add_argument("--dest", type=Path, default=ROOT / "runs" / "kronos")
    a = ap.parse_args()
    if a.action == "data":
        push_data()
    elif a.action == "run":
        push_kernel(a.hours)
    elif a.action == "status":
        subprocess.run(["kaggle", "kernels", "status", f"{USER}/{KERNEL}"])
    else:
        a.dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "kernels", "output", f"{USER}/{KERNEL}", "-p", str(a.dest)], check=True)


if __name__ == "__main__":
    main()
