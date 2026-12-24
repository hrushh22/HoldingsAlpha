"""Per bar features for each symbol. Every value at bar t uses data up to the close of bar t only."""

from __future__ import annotations

import numpy as np

from holdingsalpha.desk.data import Panel

FloatArray = np.ndarray
NAMES = ["ret1", "ret3", "ret9", "vol21", "funding", "funding9", "liq", "xs_ret3"]


def _roll_mean(x: FloatArray, w: int) -> FloatArray:
    c = np.nancumsum(np.nan_to_num(x), axis=0)
    out = np.full_like(x, np.nan)
    out[w:] = (c[w:] - c[:-w]) / w
    return out


def _roll_std(x: FloatArray, w: int) -> FloatArray:
    m = _roll_mean(x, w)
    m2 = _roll_mean(x * x, w)
    return np.asarray(np.sqrt(np.maximum(m2 - m * m, 0.0)), dtype=np.float64)


def build(panel: Panel) -> FloatArray:
    """Array of shape bars by symbols by features."""
    r = panel.ret
    ret3 = _roll_mean(r, 3) * 3
    f = np.stack(
        [
            r,
            ret3,
            _roll_mean(r, 9) * 9,
            _roll_std(r, 21),
            panel.funding * 100,
            _roll_mean(panel.funding, 9) * 100,
            np.log1p(np.nan_to_num(panel.qv)) - np.log1p(_roll_mean(np.nan_to_num(panel.qv), 63)),
            ret3 - np.nanmean(ret3, axis=1, keepdims=True),
        ],
        axis=2,
    )
    return np.asarray(np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64)


def vol_forecast(panel: Panel, window: int = 21) -> FloatArray:
    """Rolling standard deviation of bar returns. Floors at a tiny value to keep divisions safe."""
    return np.asarray(np.maximum(_roll_std(panel.ret, window), 1e-4), dtype=np.float64)
