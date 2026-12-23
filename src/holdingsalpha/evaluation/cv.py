"""Purged and combinatorial purged cross-validation with an embargo."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import combinations
from math import comb

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def _as_numeric(times: NDArray[np.generic]) -> FloatArray:
    arr = np.asarray(times)
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[ns]").astype(np.int64).astype(np.float64)
    return arr.astype(np.float64)


class CombinatorialPurgedKFold:
    """Combinatorial purged cross-validation.

    Samples are split into n_groups contiguous groups ordered by start time. Each
    split holds out n_test_groups groups. Training samples whose label interval
    overlaps a test group span are purged and an embargo drops the samples that
    follow each test group. The embargo is a fraction of the sample count.
    """

    def __init__(self, n_groups: int, n_test_groups: int, embargo: float = 0.0) -> None:
        if not 1 <= n_test_groups < n_groups:
            raise ValueError("need 1 <= n_test_groups < n_groups")
        if not 0.0 <= embargo < 1.0:
            raise ValueError("embargo must be in [0, 1)")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo = embargo

    @property
    def n_splits(self) -> int:
        """Number of train and test splits, C(N, k)."""
        return comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        """Number of backtest paths, k * C(N, k) / N."""
        return self.n_test_groups * self.n_splits // self.n_groups

    def group_bounds(self, n_samples: int) -> list[tuple[int, int]]:
        """Half-open index range of each group."""
        if n_samples < self.n_groups:
            raise ValueError("fewer samples than groups")
        edges = np.linspace(0, n_samples, self.n_groups + 1).round().astype(int)
        return [(int(edges[i]), int(edges[i + 1])) for i in range(self.n_groups)]

    def test_group_combinations(self) -> list[tuple[int, ...]]:
        """Test group ids of each split in the order the splits are yielded."""
        return list(combinations(range(self.n_groups), self.n_test_groups))

    def split(self, t_start: NDArray[np.generic], t_end: NDArray[np.generic]) -> Iterator[tuple[IntArray, IntArray]]:
        """Yield (train_idx, test_idx). Samples must be sorted by start time."""
        start = _as_numeric(t_start)
        end = _as_numeric(t_end)
        if start.shape != end.shape or start.ndim != 1:
            raise ValueError("t_start and t_end must be 1-D arrays of equal length")
        if np.any(end < start):
            raise ValueError("label end before label start")
        n_samples = start.shape[0]
        bounds = self.group_bounds(n_samples)
        embargo_n = int(np.ceil(self.embargo * n_samples))
        for test_groups in self.test_group_combinations():
            keep = np.ones(n_samples, dtype=bool)
            for g in test_groups:
                lo, hi = bounds[g]
                span_start = start[lo:hi].min()
                span_end = end[lo:hi].max()
                keep &= ~((start <= span_end) & (end >= span_start))
                keep[lo:hi] = False
                if embargo_n:
                    keep[hi : hi + embargo_n] = False
            test_idx = np.concatenate([np.arange(*bounds[g]) for g in test_groups]).astype(np.int64)
            yield np.flatnonzero(keep).astype(np.int64), test_idx

    def path_map(self) -> IntArray:
        """Array of shape (n_paths, n_groups) giving the split that supplies each group in each path."""
        seen = [0] * self.n_groups
        paths = np.zeros((self.n_paths, self.n_groups), dtype=np.int64)
        for split_id, groups in enumerate(self.test_group_combinations()):
            for g in groups:
                paths[seen[g], g] = split_id
                seen[g] += 1
        return paths

    def assemble_paths(self, split_values: Sequence[FloatArray], n_samples: int) -> FloatArray:
        """Stitch out-of-sample values into backtest paths.

        split_values[i] holds one value per sample of split i's test_idx in the
        order the split returned them. The result has shape (n_paths, n_samples).
        """
        bounds = self.group_bounds(n_samples)
        combos = self.test_group_combinations()
        if len(split_values) != len(combos):
            raise ValueError("need one value array per split")
        lookup: list[dict[int, FloatArray]] = []
        for groups, values in zip(combos, split_values, strict=True):
            sizes = [bounds[g][1] - bounds[g][0] for g in groups]
            if sum(sizes) != len(values):
                raise ValueError("value array length does not match the test set")
            offsets = np.cumsum([0, *sizes])
            lookup.append(
                {g: np.asarray(values[offsets[j] : offsets[j + 1]], dtype=np.float64) for j, g in enumerate(groups)}
            )
        out = np.zeros((self.n_paths, n_samples), dtype=np.float64)
        for p, row in enumerate(self.path_map()):
            for g, split_id in enumerate(row):
                lo, hi = bounds[g]
                out[p, lo:hi] = lookup[int(split_id)][g]
        return out


class PurgedKFold(CombinatorialPurgedKFold):
    """Purged k-fold with an embargo, the case of one test group per split."""

    def __init__(self, n_splits: int, embargo: float = 0.0) -> None:
        super().__init__(n_groups=n_splits, n_test_groups=1, embargo=embargo)
