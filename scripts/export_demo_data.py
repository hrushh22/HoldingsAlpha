"""Export small JSON files for the static demo page.

python scripts/export_demo_data.py --frame data/warehouse/finetune_frame.parquet --out docs
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import polars as pl

SERIES = ["n_holders", "hhi", "breadth_change", "conviction_net_buying", "log_held", "ret_3m", "vol_3m"]


def stocks(frame: pl.DataFrame, top: int) -> dict[str, object]:
    latest = frame["period"].max()
    names = frame.filter(pl.col("period") == latest).sort("log_held", descending=True).head(top)["ticker"].to_list()
    sub = frame.filter(pl.col("ticker").is_in(names)).sort("ticker", "period")
    periods = sorted(frame["period"].unique().to_list())
    idx = {p: i for i, p in enumerate(periods)}
    out: dict[str, dict[str, list[float | None]]] = {}
    for (t,), g in sub.group_by("ticker", maintain_order=True):
        rows = {s: [None] * len(periods) for s in SERIES}
        for r in g.iter_rows(named=True):
            for s in SERIES:
                v = r[s]
                rows[s][idx[r["period"]]] = None if v is None else round(float(v), 4)
        out[str(t)] = rows
    return {"periods": [p.isoformat() for p in periods], "series": SERIES, "stocks": out}


def forward(root: Path) -> list[dict[str, object]]:
    path = root / "scores.csv"
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top", type=int, default=600)
    ap.add_argument("--forward", type=Path, default=Path("forward"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "stocks.json").write_text(json.dumps(stocks(pl.read_parquet(a.frame), a.top), separators=(",", ":")))
    (a.out / "forward.json").write_text(json.dumps(forward(a.forward)))
    print((a.out / "stocks.json").stat().st_size)


if __name__ == "__main__":
    main()
