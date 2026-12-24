"""Attach monthly price features at each quarter end to the study frame for the fine-tuning runs.

python scripts/make_finetune_frame.py --warehouse data/warehouse
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

PRICE = ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "maxret_1m", "log_dvol"]
HOLD = ["breadth_change", "conviction_net_buying", "n_holders", "hhi", "log_held"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warehouse", type=Path, required=True)
    a = ap.parse_args()
    frame = pl.read_parquet(a.warehouse / "study_frame.parquet")
    monthly = pl.read_parquet(a.warehouse / "monthly_panel.parquet").select("ticker", "month_end", *PRICE)
    out = (
        frame.select("ticker", "period", *HOLD, "target")
        .join(monthly, left_on=["ticker", "period"], right_on=["ticker", "month_end"], how="inner")
        .sort("period", "ticker")
    )
    out.write_parquet(a.warehouse / "finetune_frame.parquet")
    print(out.height, out["period"].n_unique())


if __name__ == "__main__":
    main()
