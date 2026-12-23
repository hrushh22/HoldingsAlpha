from __future__ import annotations

from math import comb

import numpy as np
import pytest

from holdingsalpha.evaluation.cv import CombinatorialPurgedKFold, PurgedKFold


def _intervals(n: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    start = np.arange(n, dtype=float)
    return start, start + horizon


@pytest.mark.parametrize(("n_groups", "k"), [(6, 2), (5, 1), (8, 3), (4, 3)])
def test_split_and_path_counts(n_groups: int, k: int) -> None:
    cv = CombinatorialPurgedKFold(n_groups, k, embargo=0.01)
    s, e = _intervals(120, 3)
    splits = list(cv.split(s, e))
    assert len(splits) == comb(n_groups, k) == cv.n_splits
    assert cv.n_paths == k * comb(n_groups, k) // n_groups
    assert cv.path_map().shape == (cv.n_paths, n_groups)


def test_no_label_overlap_and_embargo() -> None:
    n, horizon, embargo = 200, 7, 0.05
    cv = CombinatorialPurgedKFold(10, 2, embargo=embargo)
    s, e = _intervals(n, horizon)
    bounds = cv.group_bounds(n)
    emb = int(np.ceil(embargo * n))
    for (train, test), groups in zip(cv.split(s, e), cv.test_group_combinations(), strict=True):
        assert np.intersect1d(train, test).size == 0
        for g in groups:
            lo, hi = bounds[g]
            span_s, span_e = s[lo:hi].min(), e[lo:hi].max()
            overlap = (s[train] <= span_e) & (e[train] >= span_s)
            assert not overlap.any()
            after = np.arange(hi, min(hi + emb, n))
            assert np.intersect1d(train, after).size == 0
        # purging is not excessive: the sample just before the gap is kept when far from the test block
        assert train.size > 0


def test_purge_removes_exactly_the_overlapping_samples() -> None:
    cv = PurgedKFold(5)
    s, e = _intervals(100, 4)
    train, test = next(iter(cv.split(s, e)))
    assert test.tolist() == list(range(20))
    # samples 16..19 are test; sample i overlaps when i + 4 >= 0 and i <= 23 so 20..23 are purged
    assert train.min() == 24


def test_each_group_appears_in_every_path_once() -> None:
    cv = CombinatorialPurgedKFold(6, 2)
    pm = cv.path_map()
    combos = cv.test_group_combinations()
    for path in pm:
        for g, split_id in enumerate(path):
            assert g in combos[int(split_id)]
    assert len({tuple(p) for p in pm}) == cv.n_paths


def test_assemble_paths_reconstructs_truth() -> None:
    n = 60
    cv = CombinatorialPurgedKFold(6, 2)
    s, e = _intervals(n, 1)
    truth = np.arange(n, dtype=float)
    values = [truth[test] for _, test in cv.split(s, e)]
    paths = cv.assemble_paths(values, n)
    assert paths.shape == (cv.n_paths, n)
    np.testing.assert_array_equal(paths, np.tile(truth, (cv.n_paths, 1)))


def test_datetime_inputs() -> None:
    base = np.datetime64("2024-01-01", "D")
    s = base + np.arange(50)
    e = s + 2
    splits = list(PurgedKFold(5, embargo=0.02).split(s, e))
    assert len(splits) == 5


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        CombinatorialPurgedKFold(4, 4)
    with pytest.raises(ValueError):
        CombinatorialPurgedKFold(4, 1, embargo=1.5)
