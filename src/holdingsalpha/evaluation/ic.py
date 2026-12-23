"""Rank information coefficients, their summary and decay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from holdingsalpha.evaluation.newey_west import FloatArray, newey_west_tstat


def rank_ic_by_period(panel: pl.DataFrame, signal: str, target: str, time_col: str, min_obs: int = 5) -> pl.DataFrame:
    """Spearman correlation of signal and target within each period."""
    return (
        panel.drop_nulls([signal, target, time_col])
        .group_by(time_col)
        .agg(pl.corr(signal, target, method="spearman").alias("ic"), pl.len().alias("n_obs"))
        .filter(pl.col("n_obs") >= min_obs)
        .drop_nulls("ic")
        .sort(time_col)
    )


@dataclass(frozen=True)
class ICSummary:
    """Summary of a series of per-period information coefficients."""

    mean: float
    std: float
    ir: float
    t_stat: float
    hit_rate: float
    n_periods: int


def ic_summary(ic: FloatArray, lags: int | None = None) -> ICSummary:
    """Mean, standard deviation, information ratio, Newey-West t-stat and share of positive periods."""
    arr = np.asarray(ic, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_obs = arr.shape[0]
    if n_obs < 2:
        return ICSummary(float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), n_obs)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    ir = mean / std if std > 0 else float("nan")
    return ICSummary(mean, std, ir, newey_west_tstat(arr, lags), float((arr > 0).mean()), n_obs)


def ic_decay(
    panel: pl.DataFrame,
    signal: str,
    ret: str,
    time_col: str,
    entity_col: str,
    max_horizon: int,
    lags: int | None = None,
) -> pl.DataFrame:
    """Mean rank IC of the signal against compounded forward returns over horizons 1 to max_horizon.

    The panel must hold consecutive periods per entity. Row t of ret is the return earned
    over period t and the signal at t is scored against returns from t+1 onward.
    """
    data = panel.sort(entity_col, time_col)
    rows: list[dict[str, float]] = []
    for horizon in range(1, max_horizon + 1):
        growth = pl.lit(1.0)
        for step in range(1, horizon + 1):
            growth = growth * (1.0 + pl.col(ret).shift(-step).over(entity_col))
        scored = data.with_columns((growth - 1.0).alias("_fwd"))
        ics = rank_ic_by_period(scored, signal, "_fwd", time_col)["ic"].to_numpy().astype(np.float64)
        summary = ic_summary(ics, lags)
        rows.append(
            {
                "horizon": float(horizon),
                "mean_ic": summary.mean,
                "t_stat": summary.t_stat,
                "n_periods": float(summary.n_periods),
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("horizon").cast(pl.Int64), pl.col("n_periods").cast(pl.Int64))
