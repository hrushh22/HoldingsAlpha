from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from holdingsalpha.evaluation.ic import ic_decay, ic_summary, rank_ic_by_period
from holdingsalpha.evaluation.newey_west import newey_west_tstat


def test_rank_ic_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(6), 40)
    s = rng.normal(size=t.size)
    r = 0.4 * s + rng.normal(size=t.size)
    df = pl.DataFrame({"t": t, "s": s, "r": r})
    out = rank_ic_by_period(df, "s", "r", "t")
    for period, ic in zip(out["t"], out["ic"], strict=True):
        m = t == period
        assert ic == pytest.approx(float(stats.spearmanr(s[m], r[m]).statistic))


def test_perfect_monotone_signal_gives_ic_one() -> None:
    df = pl.DataFrame({"t": [0] * 10, "s": list(range(10)), "r": [x**3 for x in range(10)]})
    assert rank_ic_by_period(df, "s", "r", "t")["ic"][0] == pytest.approx(1.0)


def test_ic_summary_values() -> None:
    ic = np.array([0.1, 0.2, -0.05, 0.15, 0.05, 0.1, 0.0, 0.12])
    s = ic_summary(ic, lags=2)
    assert s.mean == pytest.approx(ic.mean())
    assert s.std == pytest.approx(ic.std(ddof=1))
    assert s.ir == pytest.approx(ic.mean() / ic.std(ddof=1))
    assert s.t_stat == pytest.approx(newey_west_tstat(ic, 2))
    assert s.hit_rate == pytest.approx(6 / 8)
    assert s.n_periods == 8


def test_ic_decay_peaks_at_true_horizon() -> None:
    rng = np.random.default_rng(1)
    n_t, n_e = 60, 120
    signal = rng.normal(size=(n_t, n_e))
    ret = rng.normal(scale=0.01, size=(n_t, n_e))
    # the signal at t drives the return of period t+2 only
    ret[2:] += 0.01 * signal[:-2]
    df = pl.DataFrame(
        {
            "t": np.repeat(np.arange(n_t), n_e),
            "e": np.tile(np.arange(n_e), n_t),
            "s": signal.ravel(),
            "r": ret.ravel(),
        }
    )
    out = ic_decay(df, "s", "r", "t", "e", max_horizon=4)
    assert out["horizon"].to_list() == [1, 2, 3, 4]
    ics = out["mean_ic"].to_numpy()
    assert ics[1] > ics[0] + 0.1
    assert ics[1] > 0.3
    assert ics[2] > ics[0]
