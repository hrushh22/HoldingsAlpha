"""Shape and learning checks of the sequence models."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from holdingsalpha.crypto.micro.deep_lob import DeepLOBNet, EventTransformer, multi_horizon_loss  # noqa: E402


@pytest.mark.parametrize("cls", [DeepLOBNet, EventTransformer])
def test_shapes_and_fit(cls):
    torch.manual_seed(0)
    x = torch.randn(64, 50, 9)
    y = torch.stack([torch.sign(x[:, -1, 5]), torch.sign(x[:, -10:, 0].sum(1))], dim=1)
    net = cls(9, 2)
    assert net(x).shape == (64, 2, 3)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    first = multi_horizon_loss(net(x), y).item()
    for _ in range(40):
        loss = multi_horizon_loss(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.7 * first
