"""Tests for Black-76 pricing Greeks and implied volatility."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from holdingsalpha.crypto.options import black76 as b
from holdingsalpha.crypto.options.instruments import parse_instrument, year_fraction
from holdingsalpha.crypto.options.iv import implied_volatility

F, K, T, S, DF = 100.0, np.array([70.0, 90.0, 100.0, 115.0, 150.0]), 0.5, 0.6, 0.97


def test_put_call_parity() -> None:
    c = b.price(F, K, T, S, True, DF)
    p = b.price(F, K, T, S, False, DF)
    np.testing.assert_allclose(c - p, DF * (F - K), atol=1e-12)


def test_atm_closed_form() -> None:
    # at the money forward the call is F (2 N(sigma sqrt(T) / 2) - 1)
    from scipy.stats import norm

    expected = F * (2.0 * norm.cdf(S * np.sqrt(T) / 2.0) - 1.0)
    assert float(b.price(F, F, T, S, True)) == pytest.approx(expected, rel=1e-12)


def test_greeks_match_finite_differences() -> None:
    h = 1e-4
    for is_call in (True, False):
        up = b.price(F + h, K, T, S, is_call, DF)
        dn = b.price(F - h, K, T, S, is_call, DF)
        mid = b.price(F, K, T, S, is_call, DF)
        np.testing.assert_allclose(b.delta(F, K, T, S, is_call, DF), (up - dn) / (2 * h), atol=1e-7)
        np.testing.assert_allclose(b.gamma(F, K, T, S, DF), (up - 2 * mid + dn) / h**2, atol=1e-5)
        vup = b.price(F, K, T, S + h, is_call, DF)
        vdn = b.price(F, K, T, S - h, is_call, DF)
        np.testing.assert_allclose(b.vega(F, K, T, S, DF), (vup - vdn) / (2 * h), atol=1e-6)
        # theta is minus the derivative in maturity with the discount factor following the rate
        r = -np.log(DF) / T
        tup = b.price(F, K, T + h, S, is_call, np.exp(-r * (T + h)))
        tdn = b.price(F, K, T - h, S, is_call, np.exp(-r * (T - h)))
        np.testing.assert_allclose(b.theta(F, K, T, S, is_call, DF), -(tup - tdn) / (2 * h), atol=1e-6)


def test_degenerate_inputs_give_intrinsic() -> None:
    assert float(b.price(100.0, 90.0, 0.0, 0.5, True)) == 10.0
    assert float(b.price(100.0, 110.0, 0.5, 0.0, False)) == 10.0
    assert float(b.gamma(100.0, 90.0, 0.0, 0.5)) == 0.0


def test_coin_conversion_and_inverse_delta() -> None:
    usd = b.price(F, K, T, S, True)
    coin = b.usd_to_coin(usd, F)
    np.testing.assert_allclose(b.coin_to_usd(coin, F), usd)
    h = 1e-4

    def coin_price(f: float) -> np.ndarray:
        return b.usd_to_coin(b.price(f, K, T, S, True), f)

    fd = F * (coin_price(F + h) - coin_price(F - h)) / (2 * h)
    np.testing.assert_allclose(b.inverse_delta(F, K, T, S, True), fd, atol=1e-7)
    assert np.all(b.inverse_delta(F, K, T, S, True) < b.delta(F, K, T, S, True))


def test_iv_round_trip_across_strikes_and_maturities() -> None:
    strikes = np.linspace(60.0, 160.0, 21)[None, :]
    maturities = np.array([7 / 365, 30 / 365, 90 / 365, 1.0])[:, None]
    sigma = 0.35 + 0.4 * (strikes / 100 - 1.0) ** 2 + 0.1 * maturities
    for is_call in (True, False):
        px = b.price(F, strikes, maturities, sigma, is_call, DF)
        iv = implied_volatility(px, F, strikes, maturities, is_call, DF)
        # deep in the money short dated prices equal intrinsic value in floating point so they have no IV
        intrinsic = DF * (np.maximum(F - strikes, 0.0) if is_call else np.maximum(strikes - F, 0.0))
        has_time_value = px > intrinsic + 1e-9
        assert has_time_value.sum() > 60
        assert np.isfinite(iv[has_time_value]).all()
        solved = np.isfinite(iv)
        back = b.price(F, strikes, maturities, np.where(solved, iv, 0.5), is_call, DF)
        np.testing.assert_allclose(back[solved], px[solved], atol=1e-10)
        # only compare volatility where vega is not negligible
        liquid = (b.vega(F, strikes, maturities, sigma, DF) > 1e-3) & has_time_value
        np.testing.assert_allclose(iv[liquid], sigma[liquid], atol=1e-6)


def test_iv_out_of_bounds_is_nan() -> None:
    assert np.isnan(implied_volatility(10.0, 100.0, 90.0, 0.5, True))  # at intrinsic or below
    assert np.isnan(implied_volatility(9.0, 100.0, 90.0, 0.5, True))
    assert np.isnan(implied_volatility(100.0, 100.0, 90.0, 0.5, True))  # at the forward cap
    assert np.isnan(implied_volatility(95.0, 100.0, 90.0, 0.5, False))  # put above strike
    assert np.isnan(implied_volatility(5.0, 100.0, 90.0, 0.0, True))
    assert np.isnan(implied_volatility(np.nan, 100.0, 90.0, 0.5, True))
    out = implied_volatility(np.array([15.0, 9.0]), 100.0, 90.0, 0.5, True)
    assert np.isfinite(out[0]) and np.isnan(out[1])


def test_parse_instrument() -> None:
    ins = parse_instrument("BTC-26MAR27-82000-C")
    assert ins.currency == "BTC" and ins.strike == 82000.0 and ins.is_call
    assert ins.expiry == datetime(2027, 3, 26, 8, tzinfo=UTC)
    eth = parse_instrument("ETH-5JAN27-1d5-P")
    assert eth.strike == 1.5 and not eth.is_call and eth.expiry.day == 5
    with pytest.raises(ValueError):
        parse_instrument("BTC-PERPETUAL")
    with pytest.raises(ValueError):
        parse_instrument("BTC-31FEB27-80000-C")


def test_year_fraction() -> None:
    ins = parse_instrument("BTC-26MAR27-82000-C")
    snap = int(datetime(2027, 3, 25, 8, tzinfo=UTC).timestamp() * 1000)
    assert ins.year_fraction(snap) == pytest.approx(1.0 / 365.0)
    assert year_fraction(ins.expiry, ins.expiry_ms) == 0.0
