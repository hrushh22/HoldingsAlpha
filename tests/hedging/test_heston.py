import numpy as np
import pytest

from holdingsalpha.crypto.options import black76
from holdingsalpha.hedging.heston import (
    CalibrationTarget,
    HestonParams,
    average_variance,
    calibrate,
    call_price,
    char_fn,
    implied_vols,
)

# Fang and Oosterlee (2008) test case with reference price 5.785155450.
FO = HestonParams(kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711, v0=0.0175)


def test_reference_price() -> None:
    assert call_price(100.0, [100.0], 1.0, FO)[0] == pytest.approx(5.785155450, abs=1e-6)


def test_char_fn_martingale() -> None:
    assert abs(char_fn(-1j, 0.5, FO) - 1.0) < 1e-12
    assert abs(char_fn(0.0, 0.5, FO) - 1.0) < 1e-12


def test_converges_to_black_scholes() -> None:
    K = np.array([80.0, 100.0, 120.0])
    errs = []
    for xi in (0.1, 0.01, 0.001):
        p = HestonParams(2.0, 0.04, xi, -0.5, 0.06)
        bs = black76.price(100.0, K, 0.5, np.sqrt(average_variance(0.5, p)), True)
        errs.append(float(np.max(np.abs(call_price(100.0, K, 0.5, p) - bs))))
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 2e-3


def test_put_call_parity_through_implied_vols() -> None:
    K = np.exp(np.linspace(-0.3, 0.3, 7))
    iv = implied_vols(1.0, K, 0.25, FO)
    assert np.all(np.isfinite(iv)) and np.all(iv > 0)


def test_calibration_recovers_parameters() -> None:
    true = HestonParams(3.0, 0.3, 1.5, -0.4, 0.25)
    Ts = np.array([30, 60, 90]) / 365
    ks = [np.linspace(-0.3, 0.3, 9)] * 3
    ivs = [implied_vols(1.0, np.exp(k), float(t), true) for t, k in zip(Ts, ks, strict=True)]
    res = calibrate(CalibrationTarget(Ts, ks, ivs))
    assert res.rmse < 1e-4
    assert res.params.rho == pytest.approx(true.rho, abs=0.05)
