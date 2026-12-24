import numpy as np

from holdingsalpha.hedging.heston import HestonParams, call_price
from holdingsalpha.hedging.simulate import simulate

P = HestonParams(3.0, 0.3, 1.5, -0.4, 0.25)


def test_shapes_and_positivity() -> None:
    paths = simulate(P, 100.0, 30 / 365, 30, 1000, seed=0)
    assert paths.S.shape == (1000, 31) and paths.v.shape == (1000, 31)
    assert np.all(paths.S > 0) and np.all(paths.v >= 0)


def test_martingale_and_price() -> None:
    T = 30 / 365
    paths = simulate(P, 100.0, T, 30, 100_000, seed=1)
    sT = paths.S[:, -1]
    assert abs(sT.mean() - 100.0) < 3 * sT.std() / np.sqrt(sT.size)
    pay = np.maximum(sT - 100.0, 0.0)
    assert abs(pay.mean() - call_price(100.0, [100.0], T, P)[0]) < 4 * pay.std() / np.sqrt(pay.size)


def test_seed_is_reproducible() -> None:
    a = simulate(P, 100.0, 0.1, 5, 100, seed=3)
    b = simulate(P, 100.0, 0.1, 5, 100, seed=3)
    assert np.array_equal(a.S, b.S)
