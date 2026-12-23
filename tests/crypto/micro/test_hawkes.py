from __future__ import annotations

import numpy as np

from holdingsalpha.crypto.micro import hawkes as h


def test_poisson_limit_loglik() -> None:
    p = h.univariate(2.0, 0.0, 1.0)
    t = np.array([0.5, 1.0, 2.5])
    m = np.zeros(3, dtype=np.int64)
    expected = 3 * np.log(2.0) - 2.0 * 4.0
    assert np.isclose(h.log_likelihood(p, t, m, 4.0), expected)


def test_recursive_loglik_matches_direct_sum() -> None:
    p = h.HawkesParams(np.array([0.4, 0.3]), np.array([[0.3, 0.2], [0.1, 0.4]]), np.array([[1.5, 2.0], [1.0, 3.0]]))
    t, m = h.simulate(p, 60.0, np.random.default_rng(3))
    ll = 0.0
    for k in range(len(t)):
        i = m[k]
        lam = p.mu[i]
        for q in range(k):
            lam += p.alpha[i, m[q]] * p.beta[i, m[q]] * np.exp(-p.beta[i, m[q]] * (t[k] - t[q]))
        ll += np.log(lam)
    comp = p.mu * 60.0
    for i in range(2):
        for q in range(len(t)):
            comp[i] += p.alpha[i, m[q]] * (1 - np.exp(-p.beta[i, m[q]] * (60.0 - t[q])))
    ll -= comp.sum()
    assert np.isclose(h.log_likelihood(p, t, m, 60.0), ll)


def test_simulated_rate_matches_stationary_mean() -> None:
    p = h.univariate(0.5, 0.5, 2.0)
    t, _ = h.simulate(p, 4000.0, np.random.default_rng(0))
    assert abs(len(t) / 4000.0 - 0.5 / (1 - 0.5)) < 0.08


def test_fit_recovers_parameters_and_residuals_are_exponential() -> None:
    p = h.univariate(0.5, 0.5, 2.0)
    horizon = 2500.0
    t, m = h.simulate(p, horizon, np.random.default_rng(1))
    assert 2000 < len(t) < 4000
    est = h.fit(t, m, horizon, 1)
    assert abs(est.mu[0] - 0.5) < 0.1
    assert abs(h.branching_ratio(est.alpha) - 0.5) < 0.08
    assert abs(est.beta[0, 0] - 2.0) < 0.6
    res = h.time_rescaled_residuals(est, t, m, horizon)[0]
    assert abs(res.mean() - 1.0) < 0.06
    _, pval = h.ks_goodness_of_fit(res)
    assert pval > 0.01


def test_wrong_model_is_rejected_by_ks() -> None:
    p = h.univariate(0.5, 0.6, 2.0)
    t, m = h.simulate(p, 1500.0, np.random.default_rng(2))
    poisson = h.univariate(len(t) / 1500.0, 0.0, 1.0)
    res = h.time_rescaled_residuals(poisson, t, m, 1500.0)[0]
    assert h.ks_goodness_of_fit(res)[1] < 1e-3


def test_multivariate_fit_with_known_decay_and_stationarity() -> None:
    true = h.HawkesParams(np.array([0.3, 0.2]), np.array([[0.2, 0.3], [0.0, 0.3]]), np.full((2, 2), 2.0))
    horizon = 1500.0
    t, m = h.simulate(true, horizon, np.random.default_rng(5))
    est = h.fit(t, m, horizon, 2, fixed_beta=true.beta)
    assert h.branching_ratio(est.alpha) < 1.0
    assert np.allclose(est.alpha, true.alpha, atol=0.15)
    assert np.allclose(est.mu, true.mu, atol=0.08)
