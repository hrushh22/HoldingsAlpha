"""Append-only ledger of every evaluated configuration."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

COLUMNS = ["trial_id", "model", "params", "window", "metrics", "timestamp"]


class TrialLedger:
    """CSV ledger with one row per trial, used to count trials and deflate Sharpe ratios."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def _rows(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        with self.path.open(newline="") as handle:
            return list(csv.DictReader(handle))

    def record(
        self,
        model: str,
        params: dict[str, object],
        window: str,
        metrics: dict[str, float],
        timestamp: datetime | None = None,
    ) -> int:
        """Append one trial and return its id."""
        trial_id = len(self._rows()) + 1
        stamp = (timestamp or datetime.now(UTC)).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists()
        with self.path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if is_new:
                writer.writerow(COLUMNS)
            writer.writerow(
                [
                    trial_id,
                    model,
                    json.dumps(params, sort_keys=True),
                    window,
                    json.dumps(metrics, sort_keys=True),
                    stamp,
                ]
            )
        return trial_id

    def read(self) -> pl.DataFrame:
        """All trials as a table."""
        rows = self._rows()
        if not rows:
            return pl.DataFrame(schema=dict.fromkeys(COLUMNS, pl.String))
        return pl.DataFrame(rows).with_columns(pl.col("trial_id").cast(pl.Int64))

    def n_trials(self, model: str | None = None) -> int:
        """Number of recorded trials, optionally for one model."""
        rows = self._rows()
        return sum(1 for r in rows if model is None or r["model"] == model)

    def metric_values(self, metric: str = "sharpe", model: str | None = None) -> list[float]:
        """Values of one metric across trials that report it."""
        values: list[float] = []
        for r in self._rows():
            if model is not None and r["model"] != model:
                continue
            metrics = json.loads(r["metrics"])
            if metric in metrics:
                values.append(float(metrics[metric]))
        return values

    def sharpe_variance(self, metric: str = "sharpe", model: str | None = None) -> float:
        """Sample variance of the trial Sharpe ratios, the input of the deflated Sharpe ratio."""
        values = self.metric_values(metric, model)
        if len(values) < 2:
            return float("nan")
        return float(np.var(values, ddof=1))
