from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holdingsalpha.vol import deep  # noqa: E402


def _inputs(b: int = 3, seed: int = 0) -> tuple[Any, ...]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, deep.WINDOW, deep.N_FEAT, generator=g)
    hod = torch.randint(0, 24, (b, deep.WINDOW), generator=g)
    dow = torch.randint(0, 7, (b, deep.WINDOW), generator=g)
    sym = torch.randint(0, 4, (b,), generator=g)
    return x, hod, dow, sym


@pytest.mark.parametrize("kind", deep.MODELS)
def test_output_shape(kind: str) -> None:
    m = deep.VolNet(kind, 4).eval()
    with torch.no_grad():
        y = m(*_inputs())
    assert y.shape == (3, 2)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("kind", ["tcn", "s4d"])
def test_sequence_bodies_are_causal(kind: str) -> None:
    torch.manual_seed(0)
    m = deep.VolNet(kind, 4).eval()
    x, hod, dow, _ = _inputs()
    z = m.embed(x, hod, dow)
    cut = 400
    z2 = z.clone()
    z2[:, cut:] += torch.randn_like(z2[:, cut:])
    with torch.no_grad():
        if kind == "tcn":
            a = m.body.blocks(z.transpose(1, 2))[:, :, :cut]
            b = m.body.blocks(z2.transpose(1, 2))[:, :, :cut]
        else:
            a, b = z, z2
            for layer in m.body.layers:
                a, b = layer(a), layer(b)
            a, b = a[:, :cut], b[:, :cut]
    assert torch.allclose(a, b, atol=1e-5)


def test_lstm_is_causal() -> None:
    torch.manual_seed(0)
    m = deep.VolNet("lstm", 4).eval()
    x, hod, dow, _ = _inputs()
    z = m.embed(x, hod, dow)
    z2 = z.clone()
    z2[:, 400:] += 1.0
    with torch.no_grad():
        a, _ = m.body.rnn(z)
        b, _ = m.body.rnn(z2)
    assert torch.allclose(a[:, :400], b[:, :400], atol=1e-6)


def test_forecast_ignores_hours_after_the_forecast_time() -> None:
    panel = deep.simulate(("AAA", "BBB"), start="2023-06-01", end="2024-03-01", seed=1)
    fd = deep.FoldData(panel, deep.year_ms(2024), torch.device("cpu"))
    m = deep.VolNet("patchtst", 2).eval()
    pts = np.array([[0, fd.cut], [1, fd.cut + 5]])
    before = deep.predict(m, fd, pts)
    fd.x[:, deep.WINDOW + fd.cut + 6 :] = 99.0
    after = deep.predict(m, fd, pts)
    assert np.allclose(before, after)


def test_qlike_is_minimal_at_the_truth() -> None:
    r = torch.tensor([0.3, 1.0, 2.5, 7.0])
    h0 = torch.log(r)
    base = float(deep.qlike_loss(h0, r))
    assert abs(base) < 1e-6
    for d in (-0.5, -0.1, 0.1, 0.5):
        assert float(deep.qlike_loss(h0 + d, r)) > base


def test_qlike_expected_minimum_is_log_mean() -> None:
    torch.manual_seed(0)
    r = torch.distributions.Chi2(torch.tensor(5.0)).sample((20000,)) / 5.0
    grid = torch.linspace(-0.5, 0.5, 101)
    losses = torch.stack([deep.qlike_loss(torch.full_like(r, float(h)), r) for h in grid])
    best = float(grid[int(losses.argmin())])
    assert abs(best - float(torch.log(r.mean()))) < 0.02


def test_targets_sum_next_24_hours() -> None:
    rv = np.arange(1.0, 51.0)[None, :]
    y = deep.targets(rv)
    assert y[0, 0, 0] == 2.0
    assert y[0, 0, 1] == rv[0, 1:25].sum()
    assert np.isnan(y[0, -1]).all()
    rv[0, 10] = np.nan
    y = deep.targets(rv)
    assert np.isnan(y[0, 0, 1]) and np.isfinite(y[0, 10, 1])
