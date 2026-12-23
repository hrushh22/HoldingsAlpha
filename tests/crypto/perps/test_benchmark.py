from __future__ import annotations

import numpy as np

from holdingsalpha.crypto.perps.benchmark import (
    benchmark_bounds,
    benchmark_price,
    deviation_bps,
    funding_function,
)

KAPPA, IOTA, GAMMA = 1.0, 1e-4, 5e-4


def test_benchmark_satisfies_funding_equals_rate() -> None:
    spot = np.array([100.0, 2000.0])
    for r in (3e-5, 9e-4, -2e-4, 1.5e-3):
        f = benchmark_price(spot, r, KAPPA, IOTA, GAMMA)
        premium = (f - spot) / f
        assert np.allclose(funding_function(premium, KAPPA, IOTA, GAMMA), r, atol=1e-12)


def test_matches_paper_corollary() -> None:
    spot = np.array([100.0])
    r = 3e-4  # r > iota
    expected = KAPPA / (KAPPA - GAMMA - r) * spot
    assert np.allclose(benchmark_price(spot, r, KAPPA, IOTA, GAMMA), expected)
    r = -3e-4
    assert np.allclose(benchmark_price(spot, r, KAPPA, IOTA, GAMMA), KAPPA / (KAPPA + GAMMA - r) * spot)


def test_knife_edge_band_and_no_clamp_limit() -> None:
    spot = np.array([100.0])
    lo, hi = benchmark_bounds(spot, IOTA, KAPPA, IOTA, GAMMA)
    assert np.allclose(lo, KAPPA / (KAPPA + GAMMA - IOTA) * spot)
    assert np.allclose(hi, KAPPA / (KAPPA - GAMMA - IOTA) * spot)
    assert lo < hi
    # with a vanishing clamp the price is the no clamp perpetual price kappa / (kappa - r) * spot
    p = benchmark_price(spot, 2e-4, KAPPA, 0.0, 1e-12)
    assert np.allclose(p, KAPPA / (KAPPA - 2e-4) * spot)


def test_deviation() -> None:
    spot = np.array([100.0, 100.0])
    bench = benchmark_price(spot, 3e-4, KAPPA, IOTA, GAMMA)
    obs = bench * np.array([1.001, 0.999])
    assert np.allclose(deviation_bps(obs, spot, 3e-4, KAPPA, IOTA, GAMMA), [10.0, -10.0])
    inside = np.array([100.0 * (1 + 1e-4)])
    assert deviation_bps(inside, np.array([100.0]), IOTA, KAPPA, IOTA, GAMMA)[0] == 0.0
