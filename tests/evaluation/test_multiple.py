from __future__ import annotations

import numpy as np
from statsmodels.stats.multitest import multipletests

from holdingsalpha.evaluation.multiple import benjamini_hochberg, holm_bonferroni


def _p() -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.concatenate([rng.uniform(0, 0.01, 8), rng.uniform(0, 1, 30)])


def test_holm_matches_statsmodels() -> None:
    p = _p()
    reject, adj, *_ = multipletests(p, alpha=0.05, method="holm")
    res = holm_bonferroni(p, 0.05)
    np.testing.assert_allclose(res.adjusted, adj)
    np.testing.assert_array_equal(res.reject, reject)


def test_bh_matches_statsmodels() -> None:
    p = _p()
    reject, adj, *_ = multipletests(p, alpha=0.05, method="fdr_bh")
    res = benjamini_hochberg(p, 0.05)
    np.testing.assert_allclose(res.adjusted, adj)
    np.testing.assert_array_equal(res.reject, reject)


def test_textbook_example() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(holm_bonferroni(p).adjusted, [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(benjamini_hochberg(p).adjusted, [0.02, 0.04, 0.04, 0.02])
