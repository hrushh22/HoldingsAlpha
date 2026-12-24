import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holdingsalpha.dl.decision import fit, mv_weights  # noqa: E402
from holdingsalpha.portfolio.end_to_end import EqualityMeanVarianceLayer, LayerParams  # noqa: E402


def test_weights_are_dollar_neutral_with_unit_gross() -> None:
    mu = torch.randn(50)
    var = torch.rand(50) + 0.1
    w = mv_weights(mu, var)
    assert abs(float(w.sum())) < 1e-6
    assert abs(float(w.abs().sum()) - 1.0) < 1e-6


def test_matches_the_kkt_layer_up_to_scale() -> None:
    rng = np.random.default_rng(0)
    mu = rng.normal(size=12)
    var = rng.uniform(0.1, 1.0, size=12)
    ref = EqualityMeanVarianceLayer().forward(
        mu, np.diag(var), LayerParams(gamma=1.0, a=np.ones((1, 12)), b=np.zeros(1))
    )
    w = mv_weights(torch.tensor(mu), torch.tensor(var)).numpy()
    scaled = ref / np.abs(ref).sum()
    assert np.allclose(w, scaled, atol=1e-8)


def test_end_to_end_learns_a_planted_signal() -> None:
    rng = np.random.default_rng(1)
    periods = []
    for _ in range(12):
        x = rng.normal(size=(300, 3)).astype(np.float32)
        r = (0.05 * x[:, 0] + 0.1 * rng.normal(size=300)).astype(np.float32)
        periods.append((x, np.zeros(300, dtype=np.float32), r, np.full(300, 0.01, dtype=np.float32)))
    net = fit(periods[:10], "end_to_end", steps=150)
    x, _, r, var = periods[11]
    w = mv_weights(net(torch.tensor(x)), torch.tensor(var)).detach().numpy()
    assert float(w @ r) > 0
