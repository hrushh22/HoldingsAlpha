from datetime import UTC, date, datetime

import polars as pl
import pytest

from holdingsalpha.features import (
    breadth_change,
    conviction_net_buying,
    crowding,
    flow_induced_trading,
    fund_turnover,
    quarterly_changes,
)

P1, P2 = date(2024, 3, 31), date(2024, 6, 30)


def _ts(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def _panel() -> pl.DataFrame:
    rows = [
        ("A", "X", P1, 100.0, 1000.0),
        ("A", "Y", P1, 50.0, 500.0),
        ("A", "X", P2, 150.0, 1800.0),
        ("B", "X", P1, 10.0, 100.0),
        ("B", "Z", P1, 20.0, 200.0),
        ("B", "Z", P2, 20.0, 220.0),
        ("B", "Y", P2, 5.0, 60.0),
    ]
    return pl.DataFrame(rows, schema=["fund", "security", "period", "shares", "value"], orient="row").with_columns(
        pl.col("period").map_elements(_ts, return_dtype=pl.Datetime("us", "UTC")).alias("available_from")
    )


def test_entries_and_exits() -> None:
    ch = quarterly_changes(_panel())
    assert ch["period"].unique().to_list() == [P2]
    row = ch.filter((pl.col("fund") == "A") & (pl.col("security") == "Y")).row(0, named=True)
    assert row["shares"] == 0.0 and row["d_shares"] == -50.0
    row = ch.filter((pl.col("fund") == "B") & (pl.col("security") == "Y")).row(0, named=True)
    assert row["prev_shares"] == 0.0 and row["d_shares"] == 5.0
    assert ch.filter(pl.col("security") == "X")["d_shares"].sum() == 40.0


def test_breadth() -> None:
    b = breadth_change(quarterly_changes(_panel()))
    x = b.filter(pl.col("security") == "X")["breadth_change"][0]
    y = b.filter(pl.col("security") == "Y")["breadth_change"][0]
    assert x == pytest.approx(-0.5)
    assert y == pytest.approx(0.0)


def test_available_from_is_latest_input() -> None:
    ch = quarterly_changes(_panel())
    assert set(ch["available_from"].to_list()) == {_ts(P2)}


def test_conviction() -> None:
    ch = quarterly_changes(_panel())
    assets = pl.DataFrame(
        {"fund": ["A", "A", "B", "B"], "period": [P1, P2, P1, P2], "assets": [2000.0, 2000.0, 1000.0, 1000.0]}
    )
    c = conviction_net_buying(ch, assets)
    x = c.filter(pl.col("security") == "X")["conviction_net_buying"][0]
    assert x == pytest.approx((1800 - 1000) / 2000 + (0 - 100) / 1000)


def test_flow_induced() -> None:
    ch = quarterly_changes(_panel())
    flows = pl.DataFrame({"fund": ["A", "B"], "period": [P2, P2], "flow_pct": [0.1, -0.2]})
    so = pl.DataFrame({"security": ["X", "Y", "Z"], "period": [P2] * 3, "shares_out": [1000.0] * 3})
    f = flow_induced_trading(ch, flows, so)
    x = f.filter(pl.col("security") == "X")["fit"][0]
    assert x == pytest.approx((100 * 0.1 + 10 * -0.2) / 1000)


def test_crowding_and_turnover() -> None:
    ch = quarterly_changes(_panel())
    c = crowding(ch).filter(pl.col("security") == "Y")
    assert c["n_holders"][0] == 1 and c["hhi"][0] == pytest.approx(1.0)
    t = fund_turnover(ch)
    assert t.filter(pl.col("fund") == "A")["turnover"][0] == pytest.approx((800 + 500) / (1800 + 1500))
