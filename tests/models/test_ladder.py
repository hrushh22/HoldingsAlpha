from datetime import date, timedelta

import numpy as np
import polars as pl

from holdingsalpha.models import default_models, prepare, spread_turnover, walk_forward


def _frame(n_periods: int = 14, n: int = 300, signal: float = 0.5) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for t in range(n_periods):
        d = date(2020, 3, 31) + timedelta(days=91 * t)
        x = rng.normal(size=(n, 2))
        y = signal * x[:, 0] + rng.normal(size=n)
        for i in range(n):
            rows.append((f"S{i}", d, float(x[i, 0]), float(x[i, 1]), float(y[i])))
    return pl.DataFrame(rows, schema=["ticker", "period", "f1", "f2", "target"], orient="row")


def test_prepare_is_within_period() -> None:
    p = prepare(_frame(), ["f1", "f2"])
    m = p.group_by("period").agg(pl.col("f1").mean().alias("m"))["m"].to_numpy()
    assert float(np.abs(m).max()) < 1e-6
    assert abs(float(np.mean(p["rank_target"].to_numpy()))) < 1e-6


def test_walk_forward_uses_only_old_labels() -> None:
    df = prepare(_frame(), ["f1", "f2"])
    used: list[set[object]] = []

    class Spy:
        def fit(self, x: np.ndarray, y: np.ndarray) -> "Spy":
            used.append({len(x)})
            return self

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.zeros(len(x))

    out = walk_forward(df, ["f1", "f2"], {"spy": Spy}, min_train=5, embargo=2)
    tested = out["period"].unique().sort().to_list()
    periods = df["period"].unique().sort().to_list()
    assert tested[0] == periods[7]
    # first fit sees periods 0..5 only: 6 periods of 300 rows
    assert used[0] == {6 * 300}


def test_signal_is_recovered_out_of_sample() -> None:
    df = prepare(_frame(signal=1.0), ["f1", "f2"])
    out = walk_forward(df, ["f1", "f2"], {"ridge": default_models()["ridge"]}, min_train=4)
    corr = np.corrcoef(out["pred_ridge"].to_numpy(), out["target"].to_numpy())[0, 1]
    assert corr > 0.3
    st = spread_turnover(out, "pred_ridge")
    assert float(np.mean(st["long_short"].to_numpy())) > 0
