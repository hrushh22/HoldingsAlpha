"""Classical variance forecasts: EWMA, GARCH(1,1) and HAR-RV with yearly walk-forward refits.

A forecast stamped ts = t uses data up to the end of hour t and targets hours t+1 to t+h.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import optimize, signal

FloatArray = NDArray[np.float64]
HOUR_MS = 3_600_000
HORIZONS = (1, 24)
FLOOR = 1e-12
HAR_WINDOWS = (24, 168, 720)


def year_start_ms(year: int) -> int:
    return int(datetime(year, 1, 1, tzinfo=UTC).timestamp() * 1000)


def ts_year(ts_ms: int) -> int:
    return datetime.fromtimestamp(ts_ms / 1000, tz=UTC).year


def _qlike(rv: FloatArray, f: FloatArray) -> float:
    ratio = np.maximum(rv, FLOOR) / np.maximum(f, FLOOR)
    return float(np.nanmean(ratio - np.log(ratio) - 1.0))


@dataclass(frozen=True)
class Grid:
    """One symbol on a complete hourly grid. Missing hours carry nan."""

    ts: NDArray[np.int64]
    rv: FloatArray
    ret: FloatArray

    @property
    def rv_filled(self) -> FloatArray:
        s = pl.Series(self.rv).fill_nan(None).fill_null(strategy="forward").fill_null(0.0)
        return s.to_numpy().astype(np.float64)


def to_grid(df: pl.DataFrame) -> Grid:
    """Reindex one symbol's hourly rows onto a full hourly grid."""
    df = df.sort("ts")
    ts0, ts1 = int(df["ts"].min()), int(df["ts"].max())  # type: ignore[arg-type]
    full = pl.DataFrame({"ts": np.arange(ts0, ts1 + HOUR_MS, HOUR_MS, dtype=np.int64)})
    g = full.join(df.select("ts", "rv", "ret"), on="ts", how="left")
    return Grid(
        ts=g["ts"].to_numpy().astype(np.int64),
        rv=g["rv"].cast(pl.Float64).fill_null(np.nan).to_numpy().astype(np.float64),
        ret=g["ret"].cast(pl.Float64).fill_null(np.nan).to_numpy().astype(np.float64),
    )


def future_sum(rv: FloatArray, h: int) -> FloatArray:
    """Target at t: sum of rv over t+1..t+h, nan when any hour is missing or beyond the sample."""
    n = rv.shape[0]
    out = np.full(n, np.nan)
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(rv, nan=0.0))])
    bad = np.concatenate([[0], np.cumsum(np.isnan(rv).astype(np.int64))])
    idx = np.arange(n - h)
    s = cs[idx + 1 + h] - cs[idx + 1]
    nb = bad[idx + 1 + h] - bad[idx + 1]
    out[idx] = np.where(nb == 0, s, np.nan)
    return out


def trailing_mean(x: FloatArray, w: int) -> FloatArray:
    """Mean of x over t-w+1..t, nan until w values exist."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(x.shape[0], np.nan)
    out[w - 1 :] = (cs[w:] - cs[:-w]) / w
    return out


# EWMA


def ewma_path(rv: FloatArray, lam: float) -> FloatArray:
    """s_t = lam s_{t-1} + (1 - lam) rv_t, the one hour ahead forecast made at t."""
    b = np.array([1.0 - lam])
    a = np.array([1.0, -lam])
    zi = signal.lfiltic(b, a, y=[rv[0]])
    out, _ = signal.lfilter(b, a, rv, zi=zi)
    return np.asarray(out, dtype=np.float64)


def fit_ewma(rv: FloatArray, target1: FloatArray) -> float:
    """RiskMetrics decay on hourly rv chosen by QLIKE of the one hour forecast."""
    grid = np.concatenate([np.linspace(0.80, 0.98, 19), np.linspace(0.981, 0.999, 19)])
    ok = np.isfinite(target1)
    ok[:720] = False
    losses = [_qlike(target1[ok], ewma_path(rv, lam)[ok]) for lam in grid]
    return float(grid[int(np.argmin(losses))])


# GARCH(1,1)


def garch_sigma2(r: FloatArray, omega: float, alpha: float, beta: float) -> FloatArray:
    """Conditional variance of r_t given data to t-1. Element t+1 is the forecast made at t."""
    r2 = r**2
    # start value from the first 30 days only so later data never moves it
    s0 = float(np.mean(r2[:720])) if r.shape[0] else 0.0
    x = np.empty(r.shape[0] + 1)
    x[0] = s0
    x[1:] = omega + alpha * r2
    out, _ = signal.lfilter([1.0], [1.0, -beta], x, zi=[0.0])
    return np.asarray(out, dtype=np.float64)


def garch_nll(params: FloatArray, r: FloatArray) -> float:
    omega, alpha, beta = (float(p) for p in params)
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.9999:
        return 1e18
    s2 = np.maximum(garch_sigma2(r, omega, alpha, beta)[:-1], FLOOR)
    return float(0.5 * np.sum(np.log(s2) + r**2 / s2))


def fit_garch(r: FloatArray) -> tuple[float, float, float]:
    """Gaussian maximum likelihood with zero mean. omega is fitted in units of the sample variance."""
    var = float(np.mean(r**2))
    z = r / np.sqrt(var)

    def obj(p: FloatArray) -> float:
        return garch_nll(p, z)

    best: optimize.OptimizeResult | None = None
    for a0, b0 in ((0.05, 0.90), (0.10, 0.85), (0.15, 0.80)):
        x0 = np.array([1.0 - a0 - b0, a0, b0])
        res = optimize.minimize(obj, x0, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-4, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    om, al, be = (float(p) for p in best.x)
    return om * var, al, be


def garch_multi(s_next: FloatArray, omega: float, alpha: float, beta: float, h: int) -> FloatArray:
    """Sum of expected variances over the next h hours given the one step forecast."""
    p = alpha + beta
    uncond = omega / (1.0 - p)
    weights = p ** np.arange(h)
    return np.asarray(h * uncond + (s_next - uncond) * weights.sum(), dtype=np.float64)


# HAR-RV


def har_features(rv: FloatArray) -> FloatArray:
    """Daily, weekly and monthly trailing means of hourly rv at each t."""
    return np.column_stack([trailing_mean(rv, w) for w in HAR_WINDOWS])


@dataclass(frozen=True)
class HarFit:
    coef: FloatArray
    log: bool
    resid_var: float

    def predict(self, x: FloatArray) -> FloatArray:
        if self.log:
            z = np.log(np.maximum(x, FLOOR))
            mu = self.coef[0] + z @ self.coef[1:]
            return np.asarray(np.exp(mu + 0.5 * self.resid_var), dtype=np.float64)
        f = self.coef[0] + x @ self.coef[1:]
        return np.asarray(np.maximum(f, FLOOR), dtype=np.float64)


def fit_har(x: FloatArray, y: FloatArray, log: bool) -> HarFit:
    """OLS of y on the HAR features, in levels or in logs with a lognormal mean correction."""
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    xx, yy = x[ok], y[ok]
    if log:
        xx, yy = np.log(np.maximum(xx, FLOOR)), np.log(np.maximum(yy, FLOOR))
    design = np.column_stack([np.ones(xx.shape[0]), xx])
    coef, *_ = np.linalg.lstsq(design, yy, rcond=None)
    resid = yy - design @ coef
    return HarFit(coef=np.asarray(coef, dtype=np.float64), log=log, resid_var=float(np.var(resid)))


# Walk-forward driver


def _fit_mask(ts: NDArray[np.int64], cutoff: int, h: int) -> NDArray[np.bool_]:
    """Rows whose target hours all end before the cutoff."""
    return np.asarray(ts + h * HOUR_MS < cutoff, dtype=np.bool_)


def ewma_forecasts(g: Grid, cutoff: int) -> dict[int, FloatArray]:
    rv = g.rv_filled
    t1 = future_sum(g.rv, 1)
    mask = _fit_mask(g.ts, cutoff, 1)
    lam = fit_ewma(rv[mask], t1[mask])
    path = ewma_path(rv, lam)
    return {h: path * h for h in HORIZONS}


def garch_forecasts(g: Grid, cutoff: int) -> dict[int, FloatArray]:
    r = np.nan_to_num(g.ret, nan=0.0)
    mask = np.asarray(g.ts < cutoff, dtype=np.bool_)
    om, al, be = fit_garch(r[mask])
    s_next = garch_sigma2(r, om, al, be)[1:]
    return {h: garch_multi(s_next, om, al, be, h) for h in HORIZONS}


def har_forecasts(g: Grid, cutoff: int, log_by_h: dict[int, bool]) -> dict[int, FloatArray]:
    x = har_features(g.rv_filled)
    out = {}
    for h in HORIZONS:
        y = future_sum(g.rv, h)
        mask = _fit_mask(g.ts, cutoff, h)
        fit = fit_har(x[mask], y[mask], log_by_h[h])
        out[h] = fit.predict(np.nan_to_num(x, nan=FLOOR))
    return out


def choose_har_spec(g: Grid, val_year: int) -> dict[int, tuple[bool, float, float]]:
    """Fit before val_year and score QLIKE on val_year. Returns (log wins, qlike log, qlike level) per horizon."""
    x = har_features(g.rv_filled)
    lo, hi = year_start_ms(val_year), year_start_ms(val_year + 1)
    out = {}
    for h in HORIZONS:
        y = future_sum(g.rv, h)
        fit_mask = _fit_mask(g.ts, lo, h)
        val = (g.ts >= lo) & _fit_mask(g.ts, hi, h) & np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        q = {}
        for log in (True, False):
            fit = fit_har(x[fit_mask], y[fit_mask], log)
            q[log] = _qlike(y[val], fit.predict(x[val]))
        out[h] = (q[True] <= q[False], q[True], q[False])
    return out


def walk_forward(g: Grid, model: Callable[[Grid, int], dict[int, FloatArray]], first_test_year: int) -> pl.DataFrame:
    """Refit each Jan 1 on all earlier data and keep forecasts inside that year."""
    last_year = ts_year(int(g.ts[-1]))
    parts = []
    for year in range(first_test_year, last_year + 1):
        lo, hi = year_start_ms(year), year_start_ms(year + 1)
        # refit uses only rows before lo so data from later years cannot reach this year
        keep = g.ts < hi
        sub = Grid(ts=g.ts[keep], rv=g.rv[keep], ret=g.ret[keep])
        fc = model(sub, lo)
        sel = sub.ts >= lo
        for h, f in fc.items():
            parts.append(
                pl.DataFrame(
                    {"ts": sub.ts[sel], "horizon": np.full(int(sel.sum()), h, dtype=np.int32), "forecast": f[sel]}
                )
            )
    return (
        pl.concat(parts)
        if parts
        else pl.DataFrame(schema={"ts": pl.Int64, "horizon": pl.Int32, "forecast": pl.Float64})
    )


def observed_only(fc: pl.DataFrame, df: pl.DataFrame) -> pl.DataFrame:
    """Drop forecasts stamped at hours that are missing from the rv table."""
    return fc.join(df.select("ts"), on="ts", how="semi")
