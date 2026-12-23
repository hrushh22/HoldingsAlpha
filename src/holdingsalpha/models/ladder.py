"""Expanding window walk-forward fits with an explicit label embargo."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neural_network import MLPRegressor

F64 = NDArray[np.float64]


class Regressor(Protocol):
    def fit(self, x: F64, y: F64) -> object: ...
    def predict(self, x: F64) -> F64: ...


def prepare(df: pl.DataFrame, features: list[str], time_col: str = "period") -> pl.DataFrame:
    """Winsorise and standardise features per period and add a rank target in [-0.5, 0.5].

    Everything is computed inside a period so no information crosses time. Missing values
    become zero after standardising which is the cross sectional mean.
    """
    out = df
    for c in features:
        lo = pl.col(c).quantile(0.01).over(time_col)
        hi = pl.col(c).quantile(0.99).over(time_col)
        w = pl.col(c).clip(lo, hi)
        z = (w - w.mean().over(time_col)) / w.std().over(time_col)
        out = out.with_columns(pl.when(z.is_finite()).then(z).otherwise(0.0).alias(c))
    rank = pl.col("target").rank("average").over(time_col)
    return out.with_columns(((rank - 0.5) / pl.len().over(time_col) - 0.5).alias("rank_target"))


def default_models(seed: int = 0) -> dict[str, Callable[[], Regressor]]:
    """The ladder. Each entry builds a fresh unfitted model."""
    return {
        "ridge": lambda: Ridge(alpha=100.0),
        "elastic_net": lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=2000),
        "gbm": lambda: HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=500, random_state=seed
        ),
        "mlp": lambda: MLPRegressor(
            hidden_layer_sizes=(32, 16),
            alpha=1e-3,
            learning_rate_init=1e-3,
            max_iter=40,
            early_stopping=True,
            random_state=seed,
        ),
    }


def walk_forward(
    df: pl.DataFrame,
    features: list[str],
    models: dict[str, Callable[[], Regressor]],
    min_train: int = 8,
    embargo: int = 2,
    time_col: str = "period",
    label: str = "rank_target",
    subsample: int | None = 200_000,
    seed: int = 0,
) -> pl.DataFrame:
    """Predict each period from models fit only on periods at least embargo quarters earlier.

    The label of period s is the return over quarters s+1 to s+2. With embargo 2 the
    label of the newest training period ended before the test features exist.
    Returns the test rows with one prediction column per model.
    """
    periods = df[time_col].unique().sort().to_list()
    rng = np.random.default_rng(seed)
    parts: list[pl.DataFrame] = []
    for i in range(min_train + embargo, len(periods)):
        train = df.filter(pl.col(time_col).is_in(periods[: i - embargo + 1][-1000:]))
        test = df.filter(pl.col(time_col) == periods[i])
        if subsample is not None and train.height > subsample:
            idx = np.sort(rng.choice(train.height, subsample, replace=False))
            train = train[idx]
        xtr = train.select(features).to_numpy().astype(np.float64)
        ytr = train[label].to_numpy().astype(np.float64)
        xte = test.select(features).to_numpy().astype(np.float64)
        preds = {}
        for name, make in models.items():
            model = make()
            model.fit(xtr, ytr)
            preds[name] = model.predict(xte)
        parts.append(test.with_columns([pl.Series(f"pred_{k}", v) for k, v in preds.items()]))
    return pl.concat(parts) if parts else df.clear()


def spread_turnover(
    df: pl.DataFrame, pred: str, key: str = "ticker", time_col: str = "period", q: int = 5
) -> pl.DataFrame:
    """Top minus bottom quantile mean return with the share of names replaced each period."""
    ranked = df.drop_nulls([pred, "target"]).with_columns(
        ((pl.col(pred).rank("ordinal").over(time_col) - 1) * q // pl.len().over(time_col)).alias("bucket")
    )
    periods = ranked[time_col].unique().sort().to_list()
    rows = []
    prev_long: set[str] = set()
    prev_short: set[str] = set()
    for p in periods:
        g = ranked.filter(pl.col(time_col) == p)
        long = g.filter(pl.col("bucket") == q - 1)
        short = g.filter(pl.col("bucket") == 0)
        ls = float(np.mean(long["target"].to_numpy()) - np.mean(short["target"].to_numpy()))
        lset, sset = set(long[key].to_list()), set(short[key].to_list())
        if prev_long:
            turn = 1.0 - 0.5 * (len(lset & prev_long) / len(lset) + len(sset & prev_short) / len(sset))
        else:
            turn = 1.0
        rows.append({time_col: p, "long_short": ls, "turnover": float(turn)})
        prev_long, prev_short = lset, sset
    return pl.DataFrame(rows)
