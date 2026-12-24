"""Write the U1 report from the Kaggle run output.

python scripts/analyze_u1.py --run runs/kaggle --out results/u1_transformer.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.evaluation.newey_west import newey_west_tstat


def mean_t(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(newey_west_tstat(x)) if len(x) > 4 else float("nan")


def paired(ic: pl.DataFrame, a: str, b: str, size: int) -> np.ndarray:
    j = (
        ic.filter((pl.col("size") == size) & (pl.col("variant") == a))
        .join(ic.filter((pl.col("size") == size) & (pl.col("variant") == b)), on="period", suffix="_b")
        .sort("period")
    )
    return (j["ic"] - j["ic_b"]).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ic = pl.read_csv(a.run / "fold_ic.csv").drop_nulls("ic")
    meta = json.loads((a.run / "pretrain.json").read_text())
    sizes = sorted(ic["size"].unique().to_list())
    variants = sorted(ic["variant"].unique().to_list())
    n_folds = ic["period"].n_unique()
    lines = [
        "# U1: cross-sectional transformer with pretraining",
        "",
        f"Walk-forward rank information coefficient over {n_folds} test quarters on the holdings frame. Each cell",
        "is the mean over test quarters with a Newey-West t statistic. The model sees price features for all",
        "stocks and the holdings features through a branch that starts at zero. Pretraining uses monthly price",
        "features of 4,090 tickers. Fine-tuning and testing use the holdings quarters with a two quarter embargo.",
        "Models were trained on a free Kaggle GPU.",
        "",
        "## Mean rank IC by size and variant",
        "",
        "| size | " + " | ".join(variants) + " |",
        "| --- | " + " | ".join("---" for _ in variants) + " |",
    ]
    for s in sizes:
        cells = []
        for v in variants:
            x = ic.filter((pl.col("size") == s) & (pl.col("variant") == v))["ic"].to_numpy()
            m, t = mean_t(x) if len(x) else (float("nan"), float("nan"))
            cells.append(f"{m:+.4f} (t {t:.2f})")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired differences", "", "Mean IC difference with Newey-West t over the same test quarters.", ""]
    lines += ["| claim | size | comparison | mean | t |", "| --- | --- | --- | --- | --- |"]
    for s in sizes:
        for claim, x, y in (
            ("U1-a", "pre_attn", "scratch_attn"),
            ("U1-a", "pre_mlp", "scratch_mlp"),
            ("U1-b", "pre_attn", "pre_mlp"),
            ("U1-b", "scratch_attn", "scratch_mlp"),
        ):
            if x in variants and y in variants:
                m, t = mean_t(paired(ic, x, y, s))
                lines.append(f"| {claim} | {s} | {x} minus {y} | {m:+.4f} | {t:.2f} |")
    best = ic.group_by("size", "variant").agg(pl.col("ic").mean()).sort("size")
    trend = best.filter(pl.col("variant") == "pre_attn")["ic"].to_list()
    nondec = all(b >= a - 1e-9 for a, b in zip(trend, trend[1:], strict=False))
    lines += [
        "",
        "## Size trend (U1-c)",
        "",
        "Mean IC of the pretrained attention model by size: "
        + ", ".join(f"{s}: {v:+.4f}" for s, v in zip(sizes, trend, strict=False))
        + f". Performance is {'non decreasing' if nondec else 'not monotone'} in size.",
        "",
        "## Pretraining",
        "",
        "| model | parameters | validation IC | minutes |",
        "| --- | --- | --- | --- |",
        *[
            f"| {k} | {v['params']:,} | {v['val_ic']:+.4f} | {v['minutes']} |"
            for k, v in meta.get("pretrain", {}).items()
        ],
        "",
        "## Reading",
        "",
        "- A claim is supported only if the paired difference is positive with a t statistic above 2 and the pattern",
        "  holds at more than one size. Each cell above is one of many tries so a t near 2 is weak evidence.",
        "- Fine-tuning data is about 26 quarters of one universe. Small models and noisy labels make null results",
        "  likely and they would not show that pretraining or attention are useless in general.",
        "- The stock universe is survivor tilted. See coverage.md.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
