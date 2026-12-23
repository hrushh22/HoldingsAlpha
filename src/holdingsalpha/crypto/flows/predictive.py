"""Predictive regression of next day returns on flow measures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import statsmodels.api as sm
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PredictiveFit:
    """Coefficients with Newey-West standard errors."""

    names: list[str]
    coef: FloatArray
    se: FloatArray
    t: FloatArray
    p: FloatArray
    r2: float
    nobs: int
    maxlags: int

    def to_frame(self) -> pl.DataFrame:
        return pl.DataFrame({"term": self.names, "coef": self.coef, "se": self.se, "t": self.t, "p": self.p})


def build_design(
    returns: FloatArray,
    flows: dict[str, FloatArray],
    funding: FloatArray | None = None,
    standardise: bool = True,
) -> tuple[FloatArray, FloatArray, list[str]]:
    """Target is the return on day t+1. Regressors are on day t.

    Regressors are the flow measures, the day t return and the day t funding rate.
    The last day has no next return so it is dropped. Flows are z-scored when asked.
    """
    r = np.asarray(returns, dtype=np.float64)
    cols: list[FloatArray] = []
    names: list[str] = []
    for k, v in flows.items():
        x = np.asarray(v, dtype=np.float64)
        if standardise:
            x = (x - np.nanmean(x)) / np.nanstd(x, ddof=1)
        cols.append(x[:-1])
        names.append(k)
    cols.append(r[:-1])
    names.append("lag_return")
    if funding is not None:
        cols.append(np.asarray(funding, dtype=np.float64)[:-1])
        names.append("funding")
    x_mat = np.column_stack(cols)
    y = r[1:]
    return y, x_mat, names


def predictive_regression(
    returns: FloatArray,
    flows: dict[str, FloatArray],
    funding: FloatArray | None = None,
    maxlags: int = 5,
    standardise: bool = True,
) -> PredictiveFit:
    """OLS of next day return on flows with lagged return and funding controls.

    Standard errors are Newey-West (Bartlett kernel) with the given lag length
    from statsmodels. Rows with missing values are dropped.
    """
    y, x, names = build_design(returns, flows, funding, standardise)
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    xc = sm.add_constant(x[ok], has_constant="add")
    fit = sm.OLS(y[ok], xc).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return PredictiveFit(
        names=["const", *names],
        coef=np.asarray(fit.params, dtype=np.float64),
        se=np.asarray(fit.bse, dtype=np.float64),
        t=np.asarray(fit.tvalues, dtype=np.float64),
        p=np.asarray(fit.pvalues, dtype=np.float64),
        r2=float(fit.rsquared),
        nobs=int(fit.nobs),
        maxlags=maxlags,
    )
