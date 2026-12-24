import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holdingsalpha.crypto.options import black76  # noqa: E402
from holdingsalpha.hedging import deep  # noqa: E402
from holdingsalpha.hedging.benchmarks import bs_delta_positions, hedge_pnl  # noqa: E402
from holdingsalpha.hedging.heston import HestonParams, call_price  # noqa: E402
from holdingsalpha.hedging.simulate import simulate  # noqa: E402

T, N = 30 / 365, 10


def _market(cost: float, sigma: float = 0.5) -> deep.Market:
    return deep.Market(100.0, sigma, T / N, float(black76.price(100.0, 100.0, T, sigma, True)), cost)


def test_untrained_policy_is_bs_delta() -> None:
    p = simulate(HestonParams(3.0, 0.25, 1.0, -0.3, 0.25), 100.0, T, N, 200, seed=0)
    rv = deep.ewma_realised_var(p.S, p.dt, 0.25)
    m = _market(0.001)
    pos = deep.positions(deep.Policy(), p.S, rv, m)
    assert np.allclose(pos, bs_delta_positions(p.S, 100.0, 0.5, p.dt))
    pnl, _ = deep.rollout(deep.Policy().double(), torch.tensor(p.S), torch.tensor(rv), m)
    ref = hedge_pnl(p.S, pos, 100.0, m.premium, m.cost).pnl
    assert np.allclose(pnl.detach().numpy(), ref)


def test_cvar_loss_at_optimal_threshold() -> None:
    x = torch.randn(100_000, generator=torch.Generator().manual_seed(0))
    w = torch.quantile(-x, 0.95)
    assert float(deep.cvar_loss(x, w, 0.95)) == pytest.approx(deep.empirical_es(x, 0.95), abs=0.01)


def test_training_lowers_validation_es() -> None:
    hp = HestonParams(3.0, 0.3, 2.0, -0.4, 0.3)
    tr = simulate(hp, 100.0, T, N, 8000, seed=1)
    va = simulate(hp, 100.0, T, N, 4000, seed=2)
    m = deep.Market(100.0, 0.55, tr.dt, float(call_price(100.0, [100.0], T, hp)[0]), 0.002)
    res = deep.train(
        tr.S,
        deep.ewma_realised_var(tr.S, tr.dt, 0.3),
        va.S,
        deep.ewma_realised_var(va.S, va.dt, 0.3),
        m,
        deep.TrainConfig(epochs=4, batch=1000, width=16, depth=2),
    )
    bs = hedge_pnl(va.S, bs_delta_positions(va.S, 100.0, 0.55, va.dt), 100.0, m.premium, m.cost).pnl
    assert res.history[res.best_epoch][1] < float(np.mean(np.sort(-bs)[-200:]))
    assert len(res.history) == 4
