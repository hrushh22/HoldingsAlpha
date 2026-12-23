from __future__ import annotations

import numpy as np

from holdingsalpha.crypto.perps.carry import DAY_MS, CarryParams, VenueData, run_carry

HOUR = 3_600_000


def _venue(n: int, funding: float, spot: np.ndarray | None = None, perp: np.ndarray | None = None) -> VenueData:
    ts = np.arange(n, dtype=np.int64) * 8 * HOUR
    s = np.full(n, 100.0) if spot is None else spot
    p = s.copy() if perp is None else perp
    f = np.full(n, funding)
    return VenueData("v", ts, s, p, f)


def test_flat_prices_pnl_is_funding_minus_fees() -> None:
    n = 31
    params = CarryParams(capital=400_000.0, entry_threshold=0.05, exit_threshold=0.01, leverage=3.0, taker_fee_bps=5.0)
    res = run_carry([_venue(n, 0.0003)], params)
    notional = 400_000.0 / (1 + 1 / 3)
    fee = 2 * notional * 5e-4
    funding = notional * 0.0003 * (n - 2)  # entry at bar 1 after the first print, paid from bar 2
    assert np.isclose(float(res.daily["pnl"].sum()), funding - fee, rtol=1e-9)
    assert res.trades["action"].to_list() == ["entry"]
    assert np.isclose(res.trades["notional"][0], notional)


def test_exit_when_funding_falls_and_no_entry_below_threshold() -> None:
    d = _venue(20, 0.0003)
    f = d.funding.copy()
    f[10:] = 0.0
    d = VenueData(d.venue, d.ts_ms, d.spot, d.perp, f)
    res = run_carry([d], CarryParams())
    assert res.trades["action"].to_list() == ["entry", "exit"]
    res2 = run_carry([_venue(20, 0.00005)], CarryParams())
    assert res2.trades.height == 0 and res2.daily["pnl"].sum() == 0.0


def test_reverse_carry_pays_borrow_and_needs_permission() -> None:
    d = _venue(10, -0.0003)
    assert run_carry([d], CarryParams(allow_reverse=False)).trades.height == 0
    p = CarryParams(allow_reverse=True, borrow_apr=0.0, taker_fee_bps=0.0)
    p_b = CarryParams(allow_reverse=True, borrow_apr=0.5, taker_fee_bps=0.0)
    free = float(run_carry([d], p).daily["pnl"].sum())
    paid = float(run_carry([d], p_b).daily["pnl"].sum())
    assert free > 0 and paid < free
    notional = 1_000_000.0 / (1 + 1 / 3)
    assert np.isclose(free - paid, notional * 0.5 * (8 * HOUR * 8) / (365 * DAY_MS), rtol=1e-9)


def test_liquidation_of_short_perp_on_price_spike() -> None:
    n = 12
    spot = np.full(n, 100.0)
    perp = np.full(n, 100.0)
    perp[6:] = 140.0  # +40% on a 3x margin
    d = _venue(n, 0.0003, spot, perp)
    res = run_carry([d], CarryParams(leverage=3.0, maintenance_margin=0.005))
    assert "liquidation" in res.trades["action"].to_list()
    assert res.trades.filter(res.trades["action"] == "liquidation")["ts_ms"][0] == d.ts_ms[6]
    assert res.daily["pnl"].sum() < 0


def test_position_limit_caps_notional() -> None:
    p = CarryParams(position_limit={"v": 50_000.0})
    res = run_carry([_venue(10, 0.0003)], p)
    assert np.isclose(res.trades["notional"][0], 50_000.0)
