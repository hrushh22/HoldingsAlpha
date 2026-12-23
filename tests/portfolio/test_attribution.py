from __future__ import annotations

import numpy as np

from holdingsalpha.portfolio.attribution import attribute_returns


def test_components_sum_to_net() -> None:
    rng = np.random.default_rng(0)
    t, n, k = 50, 12, 3
    b = rng.normal(size=(n, k))
    f = rng.normal(scale=0.01, size=(t, k))
    eps = rng.normal(scale=0.005, size=(t, n))
    r = f @ b.T + eps
    w = rng.normal(size=(t, n)) / n
    costs = np.full(t, 0.0002)
    a = attribute_returns(w, r, b, f, costs)
    assert np.allclose(a.factor + a.specific - a.costs, a.net)
    assert np.allclose(a.specific, np.sum(w * eps, axis=1))
    assert np.allclose(a.factor_by_name.sum(axis=1), a.factor)
