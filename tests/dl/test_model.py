import pytest

torch = pytest.importorskip("torch")

from holdingsalpha.dl.model import CrossSectionNet  # noqa: E402


def _net(attention: bool) -> CrossSectionNet:
    torch.manual_seed(0)
    return CrossSectionNet(8, 4, d_model=16, n_layers=2, n_heads=4, attention=attention, dropout=0.0).eval()


def test_shapes() -> None:
    out = _net(True)(torch.randn(3, 20, 8), torch.randn(3, 20, 4))
    assert out.shape == (3, 20)


def test_attention_is_permutation_equivariant() -> None:
    net = _net(True)
    x = torch.randn(1, 12, 8)
    perm = torch.randperm(12)
    with torch.no_grad():
        a = net(x)[:, perm]
        b = net(x[:, perm])
    assert torch.allclose(a, b, atol=1e-5)


def test_attention_uses_other_stocks_and_ablation_does_not() -> None:
    x = torch.randn(1, 12, 8)
    y = x.clone()
    y[:, 5:] = torch.randn(1, 7, 8)
    with torch.no_grad():
        att = _net(True)
        assert not torch.allclose(att(x)[:, 0], att(y)[:, 0], atol=1e-6)
        plain = _net(False)
        assert torch.allclose(plain(x)[:, 0], plain(y)[:, 0], atol=1e-6)


def test_holdings_branch_starts_at_zero() -> None:
    net = _net(True)
    x = torch.randn(1, 10, 8)
    with torch.no_grad():
        assert torch.allclose(net(x), net(x, torch.randn(1, 10, 4)), atol=1e-6)
