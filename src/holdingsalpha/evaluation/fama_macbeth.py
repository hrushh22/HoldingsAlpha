"""Fama-MacBeth cross-sectional regressions with Newey-West errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from holdingsalpha.evaluation.newey_west import FloatArray, newey_west_se


@dataclass(frozen=True)
class FamaMacBethResult:
    """Per-period slopes and their time-series summary."""

    slopes: pl.DataFrame
    summary: pl.DataFrame
    avg_r2: float
    n_periods: int


def fama_macbeth(
    panel: pl.DataFrame, y: str, xs: list[str], time_col: str, lags: int | None = None
) -> FamaMacBethResult:
    """Run one cross-sectional OLS per period and average the coefficients over time."""
    data = panel.drop_nulls([y, *xs, time_col]).sort(time_col)
    terms = ["const", *xs]
    rows: list[list[float]] = []
    times: list[object] = []
    for key, group in data.group_by(time_col, maintain_order=True):
        n_obs = group.height
        if n_obs <= len(xs) + 1:
            continue
        yv = group[y].to_numpy().astype(np.float64)
        xv = group.select(xs).to_numpy().astype(np.float64)
        design = np.column_stack([np.ones(n_obs), xv])
        coef, *_ = np.linalg.lstsq(design, yv, rcond=None)
        resid = yv - design @ coef
        tss = float(((yv - yv.mean()) ** 2).sum())
        r2 = 1.0 - float(resid @ resid) / tss if tss > 0 else float("nan")
        rows.append([*coef.tolist(), r2, float(n_obs)])
        times.append(key[0])
    columns = [*terms, "r2", "n_obs"]
    slopes = (
        pl.DataFrame(rows, schema=columns, orient="row")
        if rows
        else pl.DataFrame(schema=dict.fromkeys(columns, pl.Float64))
    )
    slopes = slopes.with_columns(pl.Series(time_col, times, dtype=data.schema[time_col])).select([time_col, *columns])
    n_periods = slopes.height
    means: list[float] = []
    ses: list[float] = []
    tstats: list[float] = []
    for term in terms:
        series: FloatArray = slopes[term].to_numpy().astype(np.float64)
        mean = float(series.mean()) if n_periods else float("nan")
        se = newey_west_se(series, lags)
        means.append(mean)
        ses.append(se)
        tstats.append(mean / se if np.isfinite(se) and se > 0 else float("nan"))
    summary = pl.DataFrame({"term": terms, "mean": means, "se": ses, "t_stat": tstats})
    avg_r2 = float(np.nanmean(slopes["r2"].to_numpy())) if n_periods else float("nan")
    return FamaMacBethResult(slopes=slopes, summary=summary, avg_r2=avg_r2, n_periods=n_periods)
