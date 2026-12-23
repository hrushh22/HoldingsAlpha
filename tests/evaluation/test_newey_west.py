from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from holdingsalpha.evaluation.newey_west import default_lags, newey_west_se, newey_west_tstat, ols_hac


def _ar1(n: int, phi: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x + 0.3


def test_default_lag_rule() -> None:
    assert default_lags(100) == 4
    assert default_lags(250) == int(np.floor(4 * 2.5 ** (2 / 9)))


@pytest.mark.parametrize("lags", [None, 0, 3, 8])
def test_se_matches_statsmodels_hac(lags: int | None) -> None:
    x = _ar1(300, 0.5, 1)
    used = default_lags(300) if lags is None else lags
    fit = sm.OLS(x, np.ones(300)).fit(cov_type="HAC", cov_kwds={"maxlags": used, "use_correction": False})
    assert newey_west_se(x, lags) == pytest.approx(float(fit.bse[0]), rel=1e-10)
    assert newey_west_tstat(x, lags) == pytest.approx(float(fit.tvalues[0]), rel=1e-10)


def test_zero_lags_is_plain_standard_error() -> None:
    x = _ar1(200, 0.0, 2)
    assert newey_west_se(x, 0) == pytest.approx(x.std(ddof=0) / np.sqrt(200))


def test_ols_hac_matches_statsmodels() -> None:
    rng = np.random.default_rng(3)
    f = rng.normal(size=(250, 2))
    y = 0.1 + f @ np.array([0.5, -0.3]) + _ar1(250, 0.4, 4)
    fit = sm.OLS(y, sm.add_constant(f)).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False})
    mine = ols_hac(y, f, lags=5)
    np.testing.assert_allclose(mine.coef, fit.params, rtol=1e-10)
    np.testing.assert_allclose(mine.se, fit.bse, rtol=1e-8)
    assert mine.r2 == pytest.approx(float(fit.rsquared))
