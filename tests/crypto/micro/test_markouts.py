from __future__ import annotations

import numpy as np

from holdingsalpha.crypto.micro.markouts import markout_by_side, markouts, toxicity_summary


def _example() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mt = np.array([0.0, 1.0, 2.0, 3.0])
    mid = np.array([100.0, 100.1, 99.9, 100.0])
    ft = np.array([0.5, 1.0])
    return mt, mid, ft


def test_markouts_signed_and_nan_past_end() -> None:
    mt, mid, ft = _example()
    sides = np.array([1, -1], dtype=np.int64)
    out = markouts(ft, sides, mt, mid, np.array([1.0, 2.5]))
    assert np.isclose(out[0, 0], (100.1 - 100.0) / 100.0 * 1e4)
    assert np.isclose(out[1, 0], -(99.9 - 100.1) / 100.1 * 1e4)
    assert np.isclose(out[0, 1], 0.0)
    assert np.isnan(out[1, 1])


def test_side_averages_and_toxicity() -> None:
    mt, mid, ft = _example()
    sides = np.array([1, -1], dtype=np.int64)
    h = np.array([1.0, 2.5])
    out = markouts(ft, sides, mt, mid, h)
    by_side = markout_by_side(out, sides)
    assert np.isclose(by_side["buy"][0], out[0, 0])
    assert np.isclose(by_side["all"][1], 0.0)  # NaN ignored
    tox = toxicity_summary(out, h)
    assert tox["loss_share_1"] == 0.0
    assert np.isclose(tox["mean_1"], np.mean(out[:, 0]))
    assert "mean_2.5" in tox
