from __future__ import annotations

import numpy as np
import polars as pl

from holdingsalpha.vol import baselines as bl
from holdingsalpha.vol import evaluate as ev
from holdingsalpha.vol.data import hourly_rv


def test_qlike_minimal_at_truth() -> None:
    rv = np.array([2.0])
    grid = np.linspace(0.5, 4.0, 351)
    losses = ev.qlike(np.repeat(rv, grid.size), grid)
    assert abs(grid[int(np.argmin(losses))] - 2.0) < 1e-9
    assert ev.qlike(rv, rv)[0] == 0.0


def test_har_recovers_coefficients() -> None:
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.lognormal(0.0, 0.5, size=(n, 3))
    beta = np.array([0.1, 0.3, 0.4, 0.2])
    y = beta[0] + x @ beta[1:] + rng.normal(0, 0.01, n)
    fit = bl.fit_har(x, y, log=False)
    assert np.allclose(fit.coef, beta, atol=0.01)
    ylog = np.exp(beta[0] + np.log(x) @ beta[1:] + rng.normal(0, 0.01, n))
    fit_log = bl.fit_har(x, ylog, log=True)
    assert np.allclose(fit_log.coef, beta, atol=0.01)


def test_dm_sign() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(1.0, 0.1, 5000)
    better = base - 0.05 + rng.normal(0, 0.01, 5000)
    mean, t = ev.diebold_mariano(better, base)
    assert mean < 0 and t < -2
    _, t2 = ev.diebold_mariano(base, better)
    assert t2 > 2


def test_mcs_keeps_best() -> None:
    rng = np.random.default_rng(2)
    n = 3000
    common = rng.normal(1.0, 0.3, n)
    losses = np.column_stack([common + rng.normal(0, 0.1, n) + d for d in (0.0, 0.05, 0.2, 0.3)])
    for stat in ("Tmax", "Range"):
        res = ev.model_confidence_set(losses, ["a", "b", "c", "d"], alpha=0.1, block_len=10, n_boot=300, statistic=stat)
        assert "a" in res.included
        assert "d" not in res.included


def _synthetic_rv(n_hours: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = bl.year_start_ms(2022)
    ts = start + np.arange(n_hours, dtype=np.int64) * bl.HOUR_MS
    logv = np.zeros(n_hours)
    for i in range(1, n_hours):
        logv[i] = 0.98 * logv[i - 1] + rng.normal(0, 0.2)
    rv = 1e-5 * np.exp(logv)
    ret = rng.normal(0, np.sqrt(rv))
    return pl.DataFrame({"ts": ts, "symbol": "X", "rv": rv, "ret": ret})


def test_no_lookahead() -> None:
    df = _synthetic_rv(24 * 365 * 3 + 24 * 40, 3)
    cut = bl.year_start_ms(2024) + 24 * 100 * bl.HOUR_MS
    shocked = df.with_columns(
        pl.when(pl.col("ts") > cut).then(pl.col("rv") * 50).otherwise(pl.col("rv")).alias("rv"),
        pl.when(pl.col("ts") > cut).then(pl.col("ret") * 7).otherwise(pl.col("ret")).alias("ret"),
    )
    g0, g1 = bl.to_grid(df), bl.to_grid(shocked)
    spec = {1: True, 24: False}
    models = {
        "ewma": bl.ewma_forecasts,
        "garch": bl.garch_forecasts,
        "har": lambda g, c: bl.har_forecasts(g, c, spec),
    }
    for fn in models.values():
        a = bl.walk_forward(g0, fn, 2024).filter(pl.col("ts") <= cut)
        b = bl.walk_forward(g1, fn, 2024).filter(pl.col("ts") <= cut)
        assert a.height > 0
        assert np.allclose(a["forecast"].to_numpy(), b["forecast"].to_numpy(), rtol=1e-12, atol=0)


def test_garch_recovers_params() -> None:
    rng = np.random.default_rng(4)
    om, al, be = 1e-6, 0.08, 0.9
    n = 30000
    r = np.empty(n)
    s2 = om / (1 - al - be)
    for i in range(n):
        r[i] = rng.normal(0, np.sqrt(s2))
        s2 = om + al * r[i] ** 2 + be * s2
    f_om, f_al, f_be = bl.fit_garch(r)
    assert abs(f_al - al) < 0.02 and abs(f_be - be) < 0.03


def test_hourly_rv_and_targets() -> None:
    ts = np.arange(0, 120, dtype=np.int64) * 60_000
    close = np.exp(np.linspace(0, 0.12, 120))
    m = pl.DataFrame({"ts": ts, "open": close, "close": close, "qv": np.ones(120)})
    h = hourly_rv(m, "X")
    assert h.height == 2 and h["n"].to_list() == [60, 60]
    step = 0.12 / 119
    assert abs(h["rv"][1] - 60 * step**2) < 1e-12
    t = ev.targets(h.select("ts", "symbol", "rv"), (1,))
    assert t.height == 1 and t["ts"][0] == 0
