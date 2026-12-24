import numpy as np

from holdingsalpha.crypto.options import black76
from holdingsalpha.hedging.benchmarks import band_positions, bs_delta_positions, hedge_pnl


def _gbm(n_paths: int, n_steps: int, sigma: float, T: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    x = np.cumsum(-0.5 * sigma**2 * dt + sigma * np.sqrt(dt) * z, axis=1)
    return np.asarray(100.0 * np.exp(np.concatenate([np.zeros((n_paths, 1)), x], axis=1)))


def test_delta_hedge_error_shrinks_with_steps() -> None:
    sigma, T = 0.5, 30 / 365
    prem = float(black76.price(100.0, 100.0, T, sigma, True))
    stds = []
    for n in (30, 480):
        S = _gbm(4000, n, sigma, T, 0)
        r = hedge_pnl(S, bs_delta_positions(S, 100.0, sigma, T / n), 100.0, prem, 0.0)
        stds.append(float(r.pnl.std()))
        assert abs(r.pnl.mean()) < 4 * r.pnl.std() / np.sqrt(4000) + 1e-3
    assert stds[1] < 0.3 * stds[0]
    assert stds[1] < 0.06 * prem


def test_costs_and_turnover() -> None:
    S = np.array([[100.0, 110.0, 120.0]])
    pos = np.array([[0.5, 1.0]])
    r = hedge_pnl(S, pos, 100.0, 5.0, 0.001)
    assert r.turnover[0] == 2.0
    assert np.isclose(r.cost[0], 0.001 * (0.5 * 100 + 0.5 * 110 + 1.0 * 120))
    assert np.isclose(r.pnl[0], 5.0 + 0.5 * 10 + 1.0 * 10 - r.cost[0] - 20.0)


def test_band_zero_width_is_delta_and_trades_less() -> None:
    sigma, T, n = 0.5, 30 / 365, 30
    S = _gbm(500, n, sigma, T, 1)
    d = bs_delta_positions(S, 100.0, sigma, T / n)
    assert np.allclose(band_positions(S, 100.0, sigma, T / n, 0.001, 0.0), d)
    wide = band_positions(S, 100.0, sigma, T / n, 0.001, 3.0)
    t_d = np.abs(np.diff(d, axis=1)).sum()
    t_w = np.abs(np.diff(wide, axis=1)).sum()
    assert t_w < t_d
