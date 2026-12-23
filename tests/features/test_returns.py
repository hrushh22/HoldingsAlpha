from datetime import date

import polars as pl
import pytest

from holdingsalpha.features.returns import add_returns, quarter_end_prices, quarter_index

ENDS = [
    date(2023, 3, 31),
    date(2023, 6, 30),
    date(2023, 9, 30),
    date(2023, 12, 31),
    date(2024, 3, 31),
    date(2024, 6, 30),
]


def _prices() -> pl.DataFrame:
    # price equals 100 * 1.1 ** k at quarter k so every quarterly return is 10 percent
    closes = [100.0 * 1.1**k for k in range(len(ENDS))]
    return pl.DataFrame({"ticker": ["A"] * len(ENDS), "date": ENDS, "close": closes})


def test_quarter_end_prices_backward_within_tolerance() -> None:
    p = pl.DataFrame({"ticker": ["A", "A"], "date": [date(2023, 3, 29), date(2023, 6, 1)], "close": [10.0, 20.0]})
    out = quarter_end_prices(p, [date(2023, 3, 31), date(2023, 6, 30)])
    assert out["close"].to_list() == [10.0]


def test_target_looks_forward_and_controls_look_back() -> None:
    qe = quarter_end_prices(_prices(), ENDS)
    out = add_returns(qe).sort("qi")
    row = out.filter(pl.col("qi") == quarter_index_value(ENDS[4]))
    assert row.is_empty() or row["target"].is_null().all()
    first = out.filter(pl.col("qi") == quarter_index_value(ENDS[0]))
    assert first["target"][0] == pytest.approx(0.1)
    assert first["rev"].is_null().all() and first["mom"].is_null().all()
    late = out.filter(pl.col("qi") == quarter_index_value(ENDS[4]))
    assert late["rev"][0] == pytest.approx(0.1)
    assert late["mom"][0] == pytest.approx(1.1**3 - 1)


def test_target_not_equal_to_past_return_when_prices_vary() -> None:
    closes = [100.0, 200.0, 100.0, 100.0, 100.0, 100.0]
    df = pl.DataFrame({"ticker": ["A"] * 6, "date": ENDS, "close": closes})
    out = add_returns(quarter_end_prices(df, ENDS))
    first = out.filter(pl.col("qi") == quarter_index_value(ENDS[0]))
    # t+1 to t+2 goes from 200 to 100
    assert first["target"][0] == pytest.approx(-0.5)
    second = out.filter(pl.col("qi") == quarter_index_value(ENDS[1]))
    assert second["rev"][0] == pytest.approx(1.0)


def quarter_index_value(d: date) -> int:
    return int(pl.DataFrame({"d": [d]}).select(quarter_index("d"))[0, 0])
