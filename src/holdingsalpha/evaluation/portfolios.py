"""Quantile portfolios and factor alphas."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from holdingsalpha.evaluation.newey_west import FloatArray, ols_hac


def quantile_portfolios(
    panel: pl.DataFrame,
    signal: str,
    ret: str,
    time_col: str,
    q: int = 10,
    weight_col: str | None = None,
) -> pl.DataFrame:
    """Sort into q buckets per period and return bucket returns plus a long-short column.

    Bucket 1 holds the lowest signal and bucket q the highest. Weights are equal
    unless weight_col is given. Periods with fewer than q names are dropped.
    """
    cols = [signal, ret, time_col] + ([weight_col] if weight_col else [])
    data = panel.drop_nulls(cols)
    rank = pl.col(signal).rank("ordinal").over(time_col)
    count = pl.len().over(time_col)
    data = data.with_columns(bucket=((rank - 1) * q // count + 1).cast(pl.Int64), _n=count).filter(pl.col("_n") >= q)
    if weight_col is None:
        value = pl.col(ret).mean()
    else:
        value = (pl.col(ret) * pl.col(weight_col)).sum() / pl.col(weight_col).sum()
    long = data.group_by(time_col, "bucket").agg(value.alias("r"))
    wide = long.pivot(on="bucket", index=time_col, values="r").sort(time_col)
    names = {str(i): f"q{i}" for i in range(1, q + 1)}
    wide = wide.rename({k: v for k, v in names.items() if k in wide.columns})
    ordered = [time_col, *[f"q{i}" for i in range(1, q + 1) if f"q{i}" in wide.columns]]
    return wide.select(ordered).with_columns((pl.col(f"q{q}") - pl.col("q1")).alias("long_short"))


@dataclass(frozen=True)
class FactorAlpha:
    """Regression of a return series on factor returns."""

    alpha: float
    alpha_tstat: float
    betas: FloatArray
    beta_tstats: FloatArray
    r2: float
    n_obs: int


def factor_alpha(returns: FloatArray, factors: FloatArray, lags: int | None = None) -> FactorAlpha:
    """OLS alpha and betas with Newey-West t-statistics. Factors are a T by K array."""
    y = np.asarray(returns, dtype=np.float64)
    x = np.asarray(factors, dtype=np.float64)
    fit = ols_hac(y, x, lags=lags, add_const=True)
    return FactorAlpha(
        alpha=float(fit.coef[0]),
        alpha_tstat=float(fit.tstat[0]),
        betas=fit.coef[1:],
        beta_tstats=fit.tstat[1:],
        r2=fit.r2,
        n_obs=int(y.shape[0]),
    )
