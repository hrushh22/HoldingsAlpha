"""QLIKE loss, Diebold-Mariano tests and the Hansen model confidence set for variance forecasts.

Forecast files live at data/warehouse/vol_forecasts/{model}.parquet with columns
ts (Int64 hour start in UTC ms), symbol (str), horizon (1 or 24) and forecast (variance).
A row stamped ts = t uses data up to the end of hour t and forecasts the rv sum over hours t+1..t+h.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from holdingsalpha.evaluation.bootstrap import moving_block_bootstrap_indices
from holdingsalpha.evaluation.newey_west import default_lags, newey_west_tstat

FloatArray = NDArray[np.float64]
FLOOR = 1e-12
HOUR_MS = 3_600_000
FORECAST_SCHEMA = {"ts": pl.Int64, "symbol": pl.Utf8, "horizon": pl.Int32, "forecast": pl.Float64}


def qlike(rv: FloatArray, f: FloatArray) -> FloatArray:
    """Elementwise QLIKE rv/f - log(rv/f) - 1 with both floored at 1e-12."""
    ratio = np.maximum(np.asarray(rv, dtype=np.float64), FLOOR) / np.maximum(np.asarray(f, dtype=np.float64), FLOOR)
    return np.asarray(ratio - np.log(ratio) - 1.0, dtype=np.float64)


def targets(rv: pl.DataFrame, horizons: tuple[int, ...] = (1, 24)) -> pl.DataFrame:
    """Realised rv sum over the next h hours for every symbol and hour, only when all h hours exist."""
    parts = []
    for h in horizons:
        lead = [rv.select("symbol", (pl.col("ts") - k * HOUR_MS).alias("ts"), pl.col("rv")) for k in range(1, h + 1)]
        t = (
            pl.concat(lead)
            .group_by("symbol", "ts")
            .agg(pl.col("rv").sum().alias("target"), pl.len().alias("cnt"))
            .filter(pl.col("cnt") == h)
            .drop("cnt")
            .join(rv.select("symbol", "ts"), on=["symbol", "ts"], how="semi")
            .with_columns(pl.lit(h, dtype=pl.Int32).alias("horizon"))
        )
        parts.append(t)
    return pl.concat(parts).select("ts", "symbol", "horizon", "target")


def write_forecasts(df: pl.DataFrame, path: Path) -> None:
    out = df.select([pl.col(k).cast(v) for k, v in FORECAST_SCHEMA.items()])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)


def read_forecasts(folder: Path) -> dict[str, pl.DataFrame]:
    out = {}
    for p in sorted(folder.glob("*.parquet")):
        df = pl.read_parquet(p)
        out[p.stem] = df.select([pl.col(k).cast(v) for k, v in FORECAST_SCHEMA.items()])
    return out


def loss_panel(forecasts: dict[str, pl.DataFrame], tgt: pl.DataFrame, start_ms: int | None = None) -> pl.DataFrame:
    """Long frame of QLIKE per model on the rows that every model covers."""
    keys = ["ts", "symbol", "horizon"]
    wide = tgt
    for name, df in forecasts.items():
        f = df.filter(pl.col("forecast").is_finite()).rename({"forecast": name})
        wide = wide.join(f, on=keys, how="inner")
    if start_ms is not None:
        wide = wide.filter(pl.col("ts") >= start_ms)
    target = wide["target"].to_numpy()
    cols = {name: qlike(target, wide[name].to_numpy()) for name in forecasts}
    return wide.select(keys).with_columns([pl.Series(n, v) for n, v in cols.items()])


def pooled_series(losses: pl.DataFrame, horizon: int, models: list[str]) -> tuple[NDArray[np.int64], FloatArray]:
    """Cross sectional mean loss per hour for one horizon, shape (T, M)."""
    g = losses.filter(pl.col("horizon") == horizon).group_by("ts").agg([pl.col(m).mean() for m in models]).sort("ts")
    return g["ts"].to_numpy().astype(np.int64), g.select(models).to_numpy().astype(np.float64)


def dm_lags(n_obs: int, horizon: int) -> int:
    """Newey-West lags that cover the overlap of h step forecasts."""
    return max(default_lags(n_obs), 2 * horizon)


def diebold_mariano(loss_a: FloatArray, loss_b: FloatArray, lags: int | None = None) -> tuple[float, float]:
    """Mean of loss_a - loss_b and its Newey-West t. Negative t means a beats b."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    return float(d.mean()), newey_west_tstat(d, lags)


@dataclass(frozen=True)
class MCSResult:
    models: list[str]
    pvalues: dict[str, float]
    included: list[str]
    elimination_order: list[str]


def model_confidence_set(
    losses: FloatArray,
    names: list[str],
    alpha: float = 0.10,
    block_len: int = 24,
    n_boot: int = 1000,
    seed: int = 0,
    statistic: str = "Tmax",
) -> MCSResult:
    """Hansen, Lunde and Nason model confidence set with a moving block bootstrap.

    Tmax uses t_i = mean(L_i - mean_j L_j) / se. Range uses max_ij |mean(L_i - L_j)| / se_ij.
    """
    loss = np.asarray(losses, dtype=np.float64)
    n_obs, n_models = loss.shape
    idx = moving_block_bootstrap_indices(n_obs, min(block_len, n_obs), n_boot, seed)
    means = loss.mean(axis=0)
    boot = np.empty((n_boot, n_models))
    for j in range(n_models):
        col = loss[:, j]
        for s in range(0, n_boot, 100):
            boot[s : s + 100, j] = col[idx[s : s + 100]].mean(axis=1)
    alive = list(range(n_models))
    pvals: dict[str, float] = {}
    order: list[str] = []
    running = 0.0
    while len(alive) > 1:
        m = means[alive]
        b = boot[:, alive] - m
        if statistic == "Tmax":
            dbar = m - m.mean()
            db = b - b.mean(axis=1, keepdims=True)
            se = np.sqrt(np.maximum((db**2).mean(axis=0), 1e-300))
            t = dbar / se
            stat = float(t.max())
            boot_stat = (db / se).max(axis=1)
            worst = int(np.argmax(t))
        elif statistic == "Range":
            dij = m[:, None] - m[None, :]
            bij = b[:, :, None] - b[:, None, :]
            se = np.sqrt(np.maximum((bij**2).mean(axis=0), 1e-300))
            np.fill_diagonal(se, 1.0)
            tij = dij / se
            stat = float(np.abs(tij).max())
            boot_stat = np.abs(bij / se[None]).reshape(n_boot, -1).max(axis=1)
            dbar = m - m.mean()
            se_i = np.sqrt(np.maximum(((b - b.mean(axis=1, keepdims=True)) ** 2).mean(axis=0), 1e-300))
            worst = int(np.argmax(dbar / se_i))
        else:
            raise ValueError(f"unknown statistic {statistic}")
        p = float(np.mean(boot_stat >= stat))
        running = max(running, p)
        name = names[alive[worst]]
        pvals[name] = running
        order.append(name)
        alive.pop(worst)
    pvals[names[alive[0]]] = 1.0
    included = [n for n in names if pvals[n] >= alpha]
    return MCSResult(models=names, pvalues=pvals, included=included, elimination_order=order)
