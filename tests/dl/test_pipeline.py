import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holdingsalpha.dl.model import CrossSectionNet  # noqa: E402
from holdingsalpha.dl.pipeline import predict, rank_ic, rank_target, train, zscore  # noqa: E402


def _periods(
    n_periods: int = 6, n: int = 200, signal: float = 1.0
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
    rng = np.random.default_rng(0)
    out: list[tuple[np.ndarray, np.ndarray | None, np.ndarray]] = []
    for _ in range(n_periods):
        x = rng.normal(size=(n, 4)).astype(np.float32)
        y = signal * x[:, 0] + rng.normal(size=n)
        out.append((zscore(x), None, rank_target(y).astype(np.float32)))
    return out


def test_rank_target_range() -> None:
    r = rank_target(np.random.default_rng(1).normal(size=100))
    assert r.min() > -0.5 and r.max() < 0.5 and abs(r.mean()) < 1e-9


def test_training_learns_a_planted_signal() -> None:
    periods = _periods()
    net = CrossSectionNet(4, 0, d_model=16, n_layers=1, n_heads=2, dropout=0.0)
    train(net, periods[:5], steps=150, lr=3e-3, batch_periods=4, n_stocks=200)
    pred = predict(net, periods[5], n_stocks=200)
    assert rank_ic(pred, periods[5][2]) > 0.3
