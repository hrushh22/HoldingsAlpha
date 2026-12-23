from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from holdingsalpha.warehouse.asof import (
    NY,
    LookAheadError,
    add_trading_days,
    asof_join,
    available_from,
    current_filings,
    easter,
    filing_versions,
    holidays,
    is_trading_day,
    next_trading_day,
    session_open,
    trading_days,
    with_available_from,
)

TS = pl.Datetime("us", "UTC")

HOLIDAYS_2024 = {
    date(2024, 1, 1),
    date(2024, 1, 15),
    date(2024, 2, 19),
    date(2024, 3, 29),
    date(2024, 5, 27),
    date(2024, 6, 19),
    date(2024, 7, 4),
    date(2024, 9, 2),
    date(2024, 11, 28),
    date(2024, 12, 25),
}
HOLIDAYS_2025 = {
    date(2025, 1, 1),
    date(2025, 1, 9),  # national day of mourning
    date(2025, 1, 20),
    date(2025, 2, 17),
    date(2025, 4, 18),
    date(2025, 5, 26),
    date(2025, 6, 19),
    date(2025, 7, 4),
    date(2025, 9, 1),
    date(2025, 11, 27),
    date(2025, 12, 25),
}


def test_known_nyse_closures() -> None:
    assert set(holidays(2024)) == HOLIDAYS_2024
    assert set(holidays(2025)) == HOLIDAYS_2025


def test_easter_known_dates() -> None:
    assert easter(2024) == date(2024, 3, 31)
    assert easter(2025) == date(2025, 4, 20)
    assert easter(2019) == date(2019, 4, 21)


def test_weekend_observance_rules() -> None:
    assert date(2021, 12, 24) in holidays(2021)  # Christmas on Saturday
    assert date(2021, 12, 31) not in holidays(2021) and is_trading_day(date(2021, 12, 31))  # New Year on Saturday
    assert date(2022, 12, 26) in holidays(2022)  # Christmas on Sunday
    assert date(2023, 1, 2) in holidays(2023)  # New Year on Sunday
    assert date(2020, 7, 3) in holidays(2020)  # July 4 on Saturday
    assert date(2022, 6, 20) in holidays(2022)  # Juneteenth on Sunday
    assert date(2021, 6, 18) not in holidays(2021)  # not yet a holiday
    assert not is_trading_day(date(2024, 6, 22))


def test_calendar_navigation() -> None:
    assert next_trading_day(date(2024, 12, 24)) == date(2024, 12, 26)
    assert add_trading_days(date(2024, 12, 24), 2) == date(2024, 12, 27)
    assert add_trading_days(date(2024, 12, 26), -1) == date(2024, 12, 24)
    assert len(trading_days(date(2024, 1, 1), date(2024, 12, 31))) == 252


def test_available_from_examples() -> None:
    def ny(y: int, m: int, d: int, h: int, mi: int = 0) -> datetime:
        return datetime(y, m, d, h, mi, tzinfo=NY)

    # Accepted after the close on Tuesday: base is Wednesday open, plus one trading day is Thursday.
    assert available_from(datetime(2024, 2, 27, 21, 46, tzinfo=UTC)) == ny(2024, 2, 29, 9, 30).astimezone(UTC)
    # Accepted before the open on Tuesday: base is the same day.
    assert available_from(datetime(2024, 2, 27, 14, 5, tzinfo=UTC)) == ny(2024, 2, 28, 9, 30).astimezone(UTC)
    # Exactly at the open does not count as before the open.
    assert available_from(ny(2024, 2, 27, 9, 30)) == ny(2024, 2, 29, 9, 30).astimezone(UTC)
    # Friday evening goes to Tuesday.
    assert available_from(datetime(2024, 3, 1, 22, 0, tzinfo=UTC)) == ny(2024, 3, 5, 9, 30).astimezone(UTC)
    # Across the March 2024 clock change the open is 13:30 UTC.
    assert available_from(datetime(2024, 3, 7, 20, 0, tzinfo=UTC)) == datetime(2024, 3, 11, 13, 30, tzinfo=UTC)
    # Christmas skipped.
    assert available_from(datetime(2024, 12, 24, 20, 0, tzinfo=UTC)).astimezone(NY).date() == date(2024, 12, 27)
    # Naive input is read as UTC.
    assert available_from(datetime(2024, 2, 27, 21, 46)) == available_from(datetime(2024, 2, 27, 21, 46, tzinfo=UTC))


def test_with_available_from_falls_back_to_filing_date() -> None:
    df = pl.DataFrame(
        {
            "acceptance_time": [datetime(2024, 2, 27, 14, 5, tzinfo=UTC), None],
            "filing_date": [date(2024, 2, 27), date(2024, 2, 27)],
        },
        schema={"acceptance_time": TS, "filing_date": pl.Date},
    )
    out = with_available_from(df)["available_from"].to_list()
    assert out[0] == datetime(2024, 2, 28, 14, 30, tzinfo=UTC)
    # Filing date alone is treated as the end of that day, so use starts a day later than the early acceptance.
    assert out[1] == datetime(2024, 2, 29, 14, 30, tzinfo=UTC)


naive_times = st.datetimes(min_value=datetime(2015, 1, 1), max_value=datetime(2030, 12, 31))


@settings(deadline=None, max_examples=200)
@given(naive_times)
def test_property_available_from_is_a_future_session_open(a: datetime) -> None:
    a = a.replace(tzinfo=UTC)
    out = available_from(a)
    assert out > a
    local = out.astimezone(NY)
    assert (local.hour, local.minute) == (9, 30)
    assert is_trading_day(local.date())


@settings(deadline=None, max_examples=200)
@given(naive_times, st.integers(min_value=0, max_value=10 * 86400))
def test_property_available_from_is_monotone(a: datetime, delta: int) -> None:
    a = a.replace(tzinfo=UTC)
    assert available_from(a) <= available_from(a + timedelta(seconds=delta))


@settings(deadline=None, max_examples=300)
@given(st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31)))
def test_property_calendar_never_returns_weekend_or_holiday(d: date) -> None:
    for out in (next_trading_day(d), add_trading_days(d, 3), add_trading_days(d, -3)):
        assert out.weekday() < 5
        assert out not in holidays(out.year)
        assert is_trading_day(out)
    assert session_open(next_trading_day(d)).astimezone(NY).date() == next_trading_day(d)
    if is_trading_day(d):
        assert add_trading_days(add_trading_days(d, 5), -5) == d
    else:
        assert d.weekday() >= 5 or d in holidays(d.year)


def _frame(times: list[datetime], keys: list[str], name: str) -> pl.DataFrame:
    return pl.DataFrame(
        {name: times, "key": keys, "payload": list(range(len(times)))},
        schema={name: TS, "key": pl.String, "payload": pl.Int64},
    )


@settings(deadline=None, max_examples=100)
@given(
    st.lists(st.tuples(naive_times, st.sampled_from(["a", "b"])), min_size=1, max_size=15),
    st.lists(st.tuples(naive_times, st.sampled_from(["a", "b"])), min_size=1, max_size=15),
)
def test_property_asof_join_never_shows_a_record_early(
    records: list[tuple[datetime, str]], queries: list[tuple[datetime, str]]
) -> None:
    accepted = [r[0].replace(tzinfo=UTC) for r in records]
    right = _frame([available_from(a) for a in accepted], [r[1] for r in records], "available_from")
    left = _frame([q[0].replace(tzinfo=UTC) for q in queries], [q[1] for q in queries], "ts").drop("payload")
    out = asof_join(left, right, on="ts", by="key")
    assert out.height == left.height
    for row in out.iter_rows(named=True):
        visible = [
            (af, p)
            for af, k, p in right.select("available_from", "key", "payload").iter_rows()
            if k == row["key"] and af < row["ts"]
        ]
        if not visible:
            assert row["payload"] is None
        else:
            best = max(af for af, _ in visible)
            assert row["available_from"] < row["ts"]
            assert row["available_from"] == best


def test_asof_join_excludes_exact_equality_and_checks_dtype() -> None:
    t = datetime(2024, 1, 3, 14, 30, tzinfo=UTC)
    right = pl.DataFrame({"available_from": [t], "v": [1]}, schema={"available_from": TS, "v": pl.Int64})
    left = pl.DataFrame({"ts": [t, t + timedelta(seconds=1)]}, schema={"ts": TS})
    out = asof_join(left, right)
    assert out["v"].to_list() == [None, 1]
    with pytest.raises(TypeError):
        asof_join(pl.DataFrame({"ts": [date(2024, 1, 1)]}), right)


def test_look_ahead_error_type() -> None:
    assert issubclass(LookAheadError, AssertionError)


def _versions(avails: list[datetime]) -> pl.DataFrame:
    n = len(avails)
    return pl.DataFrame(
        {
            "accession": [f"acc{i}" for i in range(n)],
            "series_id": ["S1"] * n,
            "report_period": [date(2024, 3, 31)] * n,
            "available_from": avails,
        },
        schema={"accession": pl.String, "series_id": pl.String, "report_period": pl.Date, "available_from": TS},
    )


def test_amendment_replaces_original_only_from_its_own_availability() -> None:
    orig = datetime(2024, 5, 30, 13, 30, tzinfo=UTC)
    amend = datetime(2024, 8, 1, 13, 30, tzinfo=UTC)
    f = _versions([amend, orig])  # deliberately out of order
    v = filing_versions(f)
    assert v["accession"].to_list() == ["acc1", "acc0"]
    assert v["version"].to_list() == [1, 2]
    assert v["valid_to"].to_list() == [amend, None]
    assert current_filings(f, orig).height == 0
    assert current_filings(f, orig + timedelta(seconds=1))["accession"].to_list() == ["acc1"]
    assert current_filings(f, amend)["accession"].to_list() == ["acc1"]
    assert current_filings(f, amend + timedelta(seconds=1))["accession"].to_list() == ["acc0"]


@settings(deadline=None, max_examples=100)
@given(st.lists(naive_times, min_size=1, max_size=6, unique=True), naive_times)
def test_property_amendment_ordering(avails: list[datetime], q: datetime) -> None:
    avs = [a.replace(tzinfo=UTC) for a in avails]
    q = q.replace(tzinfo=UTC)
    f = _versions(avs)
    cur = current_filings(f, q)
    visible = [a for a in avs if a < q]
    if not visible:
        assert cur.height == 0
    else:
        assert cur.height == 1
        assert cur["available_from"][0] == max(visible)
    v = filing_versions(f)
    assert v["valid_from"].is_sorted()
    assert v["valid_to"].to_list()[:-1] == v["valid_from"].to_list()[1:]
    assert v["valid_to"][-1] is None
