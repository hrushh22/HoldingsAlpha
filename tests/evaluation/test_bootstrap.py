from __future__ import annotations

import numpy as np
import pytest

from holdingsalpha.evaluation.bootstrap import (
    bootstrap_ci,
    moving_block_bootstrap_indices,
    paired_bootstrap_diff,
    stationary_block_bootstrap_indices,
)


def test_moving_blocks_are_contiguous_and_seeded() -> None:
    idx = moving_block_bootstrap_indices(50, 5, 20, seed=1)
    assert idx.shape == (20, 50)
    assert idx.min() >= 0
    assert idx.max() < 50
    assert np.all(np.diff(idx[:, :5], axis=1) == 1)
    np.testing.assert_array_equal(idx, moving_block_bootstrap_indices(50, 5, 20, seed=1))
    assert not np.array_equal(idx, moving_block_bootstrap_indices(50, 5, 20, seed=2))


def test_stationary_mean_block_length() -> None:
    n = 400
    idx = stationary_block_bootstrap_indices(n, 10.0, 200, seed=0)
    assert idx.shape == (200, n)
    assert idx.min() >= 0
    assert idx.max() < n
    step = np.diff(idx, axis=1) % n
    breaks = np.mean(step != 1)
    assert breaks == pytest.approx(0.1, abs=0.02)


def test_stationary_wraps_and_first_index_uniform() -> None:
    idx = stationary_block_bootstrap_indices(10, 1e9, 3, seed=0)
    for row in idx:
        np.testing.assert_array_equal(row, (row[0] + np.arange(10)) % 10)


def test_ci_covers_mean_and_matches_iid_theory() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1.0, size=400)
    res = bootstrap_ci(x, n_boot=1000, block_len=2, seed=3)
    assert res.lower < 0.5 < res.upper
    half = (res.upper - res.lower) / 2
    assert half == pytest.approx(1.96 / np.sqrt(400), rel=0.25)
    assert res.estimate == pytest.approx(x.mean())


def test_ci_is_wider_for_dependent_data() -> None:
    rng = np.random.default_rng(1)
    e = rng.normal(size=600)
    x = np.zeros(600)
    for t in range(1, 600):
        x[t] = 0.8 * x[t - 1] + e[t]
    wide = bootstrap_ci(x, n_boot=500, block_len=30, seed=0)
    narrow = bootstrap_ci(x, method="moving", n_boot=500, block_len=1, seed=0)
    assert wide.upper - wide.lower > 1.5 * (narrow.upper - narrow.lower)


def test_paired_diff_detects_real_gap_and_not_a_null() -> None:
    rng = np.random.default_rng(2)
    common = rng.normal(size=300)
    a = common + 0.3 + rng.normal(scale=0.2, size=300)
    b = common + rng.normal(scale=0.2, size=300)
    res = paired_bootstrap_diff(a, b, n_boot=500, seed=1)
    assert res.lower > 0
    assert res.pvalue < 0.05
    null = paired_bootstrap_diff(b, common + rng.normal(scale=0.2, size=300), n_boot=500, seed=1)
    assert null.lower < 0 < null.upper


def test_paired_diff_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_diff(np.zeros(5), np.zeros(6))
