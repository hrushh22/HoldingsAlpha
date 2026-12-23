from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf

from holdingsalpha.portfolio.covariance import (
    default_estimators,
    ledoit_wolf_constant_corr,
    ledoit_wolf_identity,
    min_variance_weights,
    oos_min_variance_vol,
    pca_factor_cov,
    sample_cov,
)


def _factor_data(t: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    load = rng.normal(size=(n, 2))
    f = rng.normal(size=(t, 2))
    return np.asarray(f @ load.T * 0.01 + rng.normal(scale=0.01, size=(t, n)), dtype=np.float64)


def test_identity_target_matches_sklearn() -> None:
    x = _factor_data(120, 30)
    cov, shrink = ledoit_wolf_identity(x)
    ref = LedoitWolf().fit(x)
    assert np.isclose(shrink, ref.shrinkage_)
    assert np.allclose(cov, ref.covariance_)


def test_constant_corr_properties() -> None:
    x = _factor_data(80, 25)
    cov, shrink = ledoit_wolf_constant_corr(x)
    assert 0.0 <= shrink <= 1.0
    assert np.linalg.eigvalsh(cov).min() > 0
    s = x - x.mean(axis=0)
    assert np.allclose(np.diag(cov), np.diag(s.T @ s / 80))
    _, shrink_long = ledoit_wolf_constant_corr(_factor_data(4000, 25))
    assert shrink_long < shrink


def test_pca_factor_recovers_structure() -> None:
    x = _factor_data(2000, 20)
    cov, load, spec = pca_factor_cov(x, 2)
    assert load.shape == (20, 2)
    assert np.all(spec > 0)
    assert np.allclose(np.diag(cov), np.diag(sample_cov(x)))
    assert np.linalg.norm(cov - sample_cov(x)) / np.linalg.norm(sample_cov(x)) < 0.4


def test_min_variance_weights_sum_to_one() -> None:
    w = min_variance_weights(sample_cov(_factor_data(300, 10)))
    assert np.isclose(w.sum(), 1.0)


def test_oos_shrinkage_beats_sample_when_n_close_to_t() -> None:
    x = _factor_data(600, 60, seed=3)
    vol = oos_min_variance_vol(x, default_estimators(2), window=80, step=21)
    assert set(vol) == {"sample", "lw_identity", "lw_constant_corr", "pca_factor"}
    assert vol["lw_constant_corr"] < vol["sample"]
    assert vol["pca_factor"] < vol["sample"]
