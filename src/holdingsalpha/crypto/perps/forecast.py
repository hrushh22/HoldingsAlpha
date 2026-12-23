"""Funding forecasts with strictly no lookahead, plus a walk-forward evaluator.

A forecast for settlement t uses funding observed at settlements before t only.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import polars as pl
from numpy.typing import NDArray

F64 = NDArray[np.float64]


class FundingModel(Protocol):
    """A model fitted on a history and asked for the next value."""

    def fit(self, y: F64) -> None: ...

    def predict(self, y: F64) -> float:
        """Forecast the value that follows the history y."""
        ...


class Persistence:
    """The next funding equals the last one."""

    def fit(self, y: F64) -> None:
        return None

    def predict(self, y: F64) -> float:
        return float(y[-1])


def _ols(x: F64, y: F64) -> F64:
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return np.asarray(coef, dtype=np.float64)


class AutoRegression:
    """AR(p) with intercept fitted by ordinary least squares."""

    def __init__(self, p: int) -> None:
        self.p = p
        self.coef: F64 = np.zeros(p + 1)

    def fit(self, y: F64) -> None:
        p = self.p
        rows = np.column_stack([np.ones(len(y) - p)] + [y[p - k : len(y) - k] for k in range(1, p + 1)])
        self.coef = _ols(rows, y[p:])

    def predict(self, y: F64) -> float:
        lags = y[::-1][: self.p]
        return float(self.coef[0] + self.coef[1:] @ lags)


class HAR:
    """Regression on the last value and the means of the last 3 and 21 settlements."""

    windows = (1, 3, 21)

    def __init__(self) -> None:
        self.coef: F64 = np.zeros(4)

    @staticmethod
    def _row(y: F64, end: int) -> F64:
        return np.array([1.0] + [float(np.mean(y[end - w : end])) for w in HAR.windows])

    def fit(self, y: F64) -> None:
        start = max(self.windows)
        x = np.array([self._row(y, t) for t in range(start, len(y))])
        self.coef = _ols(x, y[start:])

    def predict(self, y: F64) -> float:
        return float(self._row(y, len(y)) @ self.coef)


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """Feature table for gradient boosting. Row t only uses rows up to t - 1.

    Input columns: ts_ms, funding_rate and optionally premium, basis, open_interest and dispersion,
    all ordered by time. The target is the funding rate at the row's own settlement.
    """
    out = df.select(pl.col("ts_ms"), pl.col("funding_rate").alias("target"))
    exprs: list[pl.Expr] = []
    f = pl.col("funding_rate")
    for lag in (1, 2, 3):
        exprs.append(f.shift(lag).alias(f"funding_lag{lag}"))
    exprs.append(f.shift(1).rolling_mean(3).alias("funding_mean3"))
    exprs.append(f.shift(1).rolling_mean(21).alias("funding_mean21"))
    for col in ("premium", "basis", "dispersion"):
        if col in df.columns:
            exprs.append(pl.col(col).shift(1).alias(f"{col}_lag1"))
    if "open_interest" in df.columns:
        oi = pl.col("open_interest")
        exprs.append((oi.shift(1) / oi.shift(2) - 1.0).alias("oi_change_lag1"))
    return out.with_columns(df.select(exprs))


def walk_forward(y: F64, models: dict[str, FundingModel], initial: int, refit_every: int = 1) -> dict[str, F64]:
    """Expanding window evaluation. Returns forecast errors (forecast minus actual) for t >= initial.

    Each model is refitted on y[:t] every refit_every steps and predicts y[t] from y[:t].
    """
    errors: dict[str, list[float]] = {name: [] for name in models}
    for t in range(initial, len(y)):
        history = y[:t]
        for name, model in models.items():
            if (t - initial) % refit_every == 0:
                model.fit(history)
            errors[name].append(model.predict(history) - float(y[t]))
    return {name: np.array(e, dtype=np.float64) for name, e in errors.items()}
