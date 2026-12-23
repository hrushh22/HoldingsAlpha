from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from holdingsalpha.crypto.flows import predictive as pr


def simulate(seed: int = 0, n: int = 1500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    flow = rng.normal(size=n)
    fund = rng.normal(size=n) * 0.01
    ret = np.zeros(n)
    for t in range(1, n):
        ret[t] = 0.002 * flow[t - 1] + 0.05 * ret[t - 1] + rng.normal(0, 0.01)
    return ret, flow, fund


def test_design_alignment() -> None:
    ret = np.arange(6, dtype=np.float64)
    y, x, names = pr.build_design(ret, {"f": ret * 10}, ret * 100, standardise=False)
    assert names == ["f", "lag_return", "funding"]
    assert y.tolist() == [1, 2, 3, 4, 5]
    assert x[0].tolist() == [0, 0, 0] and x[4].tolist() == [40, 4, 400]


def test_matches_statsmodels_hac_and_manual_newey_west() -> None:
    ret, flow, fund = simulate()
    fit = pr.predictive_regression(ret, {"flow": flow}, fund, maxlags=4, standardise=False)
    y, x, _ = pr.build_design(ret, {"flow": flow}, fund, standardise=False)
    xc = sm.add_constant(x)
    ref = sm.OLS(y, xc).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    assert np.allclose(fit.coef, ref.params)
    assert np.allclose(fit.se, ref.bse)
    # manual Bartlett kernel sandwich
    beta = np.linalg.lstsq(xc, y, rcond=None)[0]
    u = y - xc @ beta
    xu = xc * u[:, None]
    s = xu.T @ xu
    for lag in range(1, 5):
        g = xu[lag:].T @ xu[:-lag]
        s += (1 - lag / 5) * (g + g.T)
    bread = np.linalg.inv(xc.T @ xc)
    manual = np.sqrt(np.diag(bread @ s @ bread))
    assert np.allclose(fit.se, manual, rtol=1e-8)


def test_recovers_coefficient_and_frame() -> None:
    ret, flow, fund = simulate(3)
    fit = pr.predictive_regression(ret, {"flow": flow}, fund, standardise=False)
    i = fit.names.index("flow")
    assert fit.coef[i] == pytest.approx(0.002, abs=0.0008)
    assert fit.p[i] < 0.05
    assert fit.nobs == len(ret) - 1
    assert fit.to_frame().height == 4


def test_nan_rows_dropped() -> None:
    ret, flow, fund = simulate(5, 300)
    flow = flow.copy()
    flow[10] = np.nan
    fit = pr.predictive_regression(ret, {"flow": flow}, fund)
    assert fit.nobs == 299 - 1
