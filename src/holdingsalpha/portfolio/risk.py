"""Value at risk, expected shortfall, backtest tests, drawdowns and factor exposure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.special import xlogy

Array = NDArray[np.float64]


def historical_var(returns: Array, alpha: float = 0.01) -> float:
    """Historical value at risk as a positive loss at tail probability alpha."""
    return float(-np.quantile(returns, alpha))


def historical_es(returns: Array, alpha: float = 0.01) -> float:
    """Historical expected shortfall as the mean loss beyond the value at risk."""
    q = np.quantile(returns, alpha)
    return float(-returns[returns <= q].mean())


def parametric_var(mean: float, sd: float, alpha: float = 0.01) -> float:
    """Normal value at risk."""
    return float(-(mean + sd * stats.norm.ppf(alpha)))


def parametric_es(mean: float, sd: float, alpha: float = 0.01) -> float:
    """Normal expected shortfall."""
    return float(-mean + sd * stats.norm.pdf(stats.norm.ppf(alpha)) / alpha)


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest class

    statistic: float
    pvalue: float


def kupiec_pof(hits: NDArray[np.bool_], alpha: float) -> TestResult:
    """Kupiec proportion of failures likelihood ratio test with one degree of freedom."""
    n = int(hits.shape[0])
    x = int(hits.sum())
    ll0 = xlogy(n - x, 1.0 - alpha) + xlogy(x, alpha)
    pi = x / n
    ll1 = xlogy(n - x, 1.0 - pi) + xlogy(x, pi)
    lr = float(-2.0 * (ll0 - ll1))
    return TestResult(lr, float(stats.chi2.sf(lr, 1)))


def christoffersen_independence(hits: NDArray[np.bool_]) -> TestResult:
    """Christoffersen test that exceedances are not clustered, one degree of freedom."""
    h = hits.astype(int)
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11)
    lr = float(-2.0 * (ll0 - ll1))
    return TestResult(lr, float(stats.chi2.sf(lr, 1)))


def christoffersen_cc(hits: NDArray[np.bool_], alpha: float) -> TestResult:
    """Conditional coverage test: Kupiec plus independence, two degrees of freedom."""
    lr = kupiec_pof(hits, alpha).statistic + christoffersen_independence(hits).statistic
    return TestResult(lr, float(stats.chi2.sf(lr, 2)))


def drawdown_series(returns: Array) -> Array:
    """Drawdown from the running peak of compounded wealth, zero or negative."""
    wealth = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return np.asarray(wealth / peak - 1.0, dtype=np.float64)


def max_drawdown(returns: Array) -> float:
    """Largest peak to trough loss as a positive number."""
    return float(-drawdown_series(returns).min())


@dataclass(frozen=True)
class FactorFit:
    alpha: float
    betas: Array
    tstats: Array
    r2: float


def factor_exposure(returns: Array, factors: Array) -> FactorFit:
    """OLS regression of returns on factor returns with an intercept."""
    t = returns.shape[0]
    x = np.column_stack([np.ones(t), factors])
    coef, *_ = np.linalg.lstsq(x, returns, rcond=None)
    resid = returns - x @ coef
    dof = t - x.shape[1]
    s2 = float(resid @ resid) / dof
    se = np.sqrt(s2 * np.diag(np.linalg.inv(x.T @ x)))
    tot = float(np.sum((returns - returns.mean()) ** 2))
    r2 = 1.0 - float(resid @ resid) / tot if tot > 0 else 0.0
    return FactorFit(float(coef[0]), coef[1:], coef[1:] / se[1:], r2)
