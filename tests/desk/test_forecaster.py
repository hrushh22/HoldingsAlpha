from typing import Any

import numpy as np
import pytest

from holdingsalpha.desk import features, forecaster

from .conftest import make_panel


def _data(n: int = 200) -> tuple[Any, Any]:
    p = make_panel(n, seed=3)
    return features.build(p), p.ret


def test_windows_and_targets_shapes() -> None:
    feat, ret = _data()
    t = np.arange(forecaster.WINDOW, 60)
    x = forecaster.windows(feat, t)
    y = forecaster.targets(ret, t)
    assert x.shape == (len(t) * 4, forecaster.WINDOW, feat.shape[2])
    assert y.shape == (len(t) * 4,)
    assert abs(y.reshape(len(t), 4).sum(axis=1)).max() < 1e-6


def test_ridge_walk_forward() -> None:
    feat, ret = _data()
    pred = forecaster.walk_forward(feat, ret, [100, 150], model="ridge")
    assert pred.shape == ret.shape
    assert (pred[:100] == 0).all()
    assert np.isfinite(pred).all() and np.abs(pred[100:199]).sum() > 0
    again = forecaster.walk_forward(feat, ret, [100, 150], model="ridge")
    assert np.allclose(pred, again)


def test_ridge_walk_forward_ignores_future() -> None:
    feat, ret = _data()
    base = forecaster.walk_forward(feat, ret, [100], model="ridge")
    ret2, feat2 = ret.copy(), feat.copy()
    ret2[150:] = 5.0
    feat2[150:] = 9.0
    alt = forecaster.walk_forward(feat2, ret2, [100], model="ridge")
    assert np.allclose(base[100:149], alt[100:149])


def test_gru_walk_forward() -> None:
    pytest.importorskip("torch")
    feat, ret = _data(120)
    pred = forecaster.walk_forward(feat, ret, [90], model="gru")
    assert pred.shape == ret.shape and np.isfinite(pred).all()
