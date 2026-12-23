"""Point-in-time core: NYSE calendar, record availability and strict as-of joins.

A filing is usable from `available_from(acceptance_time)`. The rule is: find the first
regular session open strictly after the acceptance moment and then move one further
trading day. Every as-of helper in the repo goes through this module so that no feature
can read a record before the market could have known it.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from functools import cache
from zoneinfo import ZoneInfo

import polars as pl

NY = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
OPEN_TIME = time(9, 30)

# One off full day closures outside the standard holiday rules.
SPECIAL_CLOSURES: frozenset[date] = frozenset(
    {
        date(2001, 9, 11),
        date(2001, 9, 12),
        date(2001, 9, 13),
        date(2001, 9, 14),
        date(2004, 6, 11),
        date(2007, 1, 2),
        date(2012, 10, 29),
        date(2012, 10, 30),
        date(2018, 12, 5),
        date(2025, 1, 9),
    }
)


class LookAheadError(AssertionError):
    """Raised when a join would expose a record before its available_from."""


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def easter(year: int) -> date:
    """Western Easter Sunday by the anonymous Gregorian algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month, day = divmod(h + el - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@cache
def holidays(year: int) -> frozenset[date]:
    """Regular NYSE holidays falling in a calendar year, with weekend observance.

    New Year's Day on a Saturday is not observed on the prior Friday. Juneteenth counts
    from 2022. Martin Luther King day counts from 1998.
    """
    days: set[date] = set()
    jan1 = date(year, 1, 1)
    if jan1.weekday() != 5:
        days.add(_observed(jan1))
    if year >= 1998:
        days.add(_nth_weekday(year, 1, 0, 3))
    days.add(_nth_weekday(year, 2, 0, 3))
    days.add(easter(year) - timedelta(days=2))
    days.add(_last_weekday(year, 5, 0))
    if year >= 2022:
        days.add(_observed(date(year, 6, 19)))
    days.add(_observed(date(year, 7, 4)))
    days.add(_nth_weekday(year, 9, 0, 1))
    days.add(_nth_weekday(year, 11, 3, 4))
    days.add(_observed(date(year, 12, 25)))
    days |= {d for d in SPECIAL_CLOSURES if d.year == year}
    return frozenset(days)


def is_trading_day(d: date) -> bool:
    """True when the NYSE holds a regular session on the date."""
    return d.weekday() < 5 and d not in holidays(d.year)


def next_trading_day(d: date) -> date:
    """First trading day strictly after the date."""
    d += timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def add_trading_days(d: date, n: int) -> date:
    """Move n trading days forward or backward. The start date need not be a trading day."""
    step = 1 if n >= 0 else -1
    remaining = abs(n)
    while remaining:
        d += timedelta(days=step)
        if is_trading_day(d):
            remaining -= 1
    return d


def trading_days(start: date, end: date) -> list[date]:
    """All trading days in the closed interval."""
    out: list[date] = []
    d = start
    while d <= end:
        if is_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def session_open(d: date) -> datetime:
    """Regular session open (09:30 New York) as a UTC datetime."""
    return datetime.combine(d, OPEN_TIME, tzinfo=NY).astimezone(UTC)


def _as_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def available_from(acceptance_time: datetime, lag_trading_days: int = 1) -> datetime:
    """First moment a record accepted at the given time may be used, as a UTC datetime.

    Naive datetimes are read as UTC. The base is the first session open strictly after
    acceptance and the result is the open of the trading day `lag_trading_days` later.
    """
    local = _as_utc(acceptance_time).astimezone(NY)
    d = local.date()
    before_open = local < datetime.combine(d, OPEN_TIME, tzinfo=NY)
    base = d if is_trading_day(d) and before_open else next_trading_day(d)
    return session_open(add_trading_days(base, lag_trading_days))


def filing_date_as_acceptance(filing_date: date) -> datetime:
    """Worst case acceptance moment when only a filing date is known: end of that day in New York."""
    return datetime.combine(filing_date, time(23, 59, 59), tzinfo=NY).astimezone(UTC)


def with_available_from(
    df: pl.DataFrame,
    acceptance_col: str = "acceptance_time",
    filing_date_col: str = "filing_date",
    out_col: str = "available_from",
) -> pl.DataFrame:
    """Add the availability column. Rows without an acceptance time fall back to the filing date."""
    accepted = df[acceptance_col].to_list() if acceptance_col in df.columns else [None] * df.height
    filed = df[filing_date_col].to_list()
    cache: dict[datetime, datetime] = {}
    values: list[datetime | None] = []
    for acc, fd in zip(accepted, filed, strict=True):
        if acc is None:
            if fd is None:
                values.append(None)
                continue
            acc = filing_date_as_acceptance(fd)
        if acc not in cache:
            cache[acc] = available_from(acc)
        values.append(cache[acc])
    return df.with_columns(pl.Series(out_col, values, dtype=pl.Datetime("us", "UTC")))


@contextmanager
def sorted_inputs() -> Iterator[None]:
    """Silence the polars notice that sortedness cannot be checked with `by` groups.

    Callers using it must sort both frames on the join key first.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked")
        yield


def _as_list(by: str | Sequence[str] | None) -> list[str]:
    if by is None:
        return []
    return [by] if isinstance(by, str) else list(by)


def asof_join(
    left: pl.DataFrame,
    right: pl.DataFrame,
    on: str = "ts",
    by: str | Sequence[str] | None = None,
    available_col: str = "available_from",
    suffix: str = "_right",
) -> pl.DataFrame:
    """Attach the latest right row that was available strictly before each left timestamp.

    `on` is the timestamp column of the left frame and `available_col` is the availability
    column of the right frame. The match is backward and excludes exact equality. A final
    check re-verifies the guarantee and raises LookAheadError if it ever fails.
    """
    if left.schema[on] != right.schema[available_col]:
        raise TypeError(
            f"dtype mismatch: left {on} is {left.schema[on]}, right {available_col} is {right.schema[available_col]}"
        )
    keys = _as_list(by)
    probe = "__avail__"
    right_sorted = right.with_columns(pl.col(available_col).alias(probe)).sort(probe)
    with sorted_inputs():
        out = left.sort(on).join_asof(
            right_sorted,
            left_on=on,
            right_on=probe,
            by=keys or None,
            strategy="backward",
            allow_exact_matches=False,
            suffix=suffix,
        )
    bad = out.filter(pl.col(probe).is_not_null() & ~(pl.col(probe) < pl.col(on)))
    if bad.height:
        raise LookAheadError(f"{bad.height} rows matched a record not yet available")
    return out.drop(probe)


def filing_versions(
    filings: pl.DataFrame,
    keys: Sequence[str] = ("series_id", "report_period"),
    available_col: str = "available_from",
) -> pl.DataFrame:
    """Order the versions of each fund and period and give each its validity window.

    An amendment supersedes the earlier version only from its own availability. The
    result has `version` (1 for the original) and `valid_from` and `valid_to` where the
    last version has a null `valid_to`.
    """
    k = list(keys)
    return (
        filings.sort([*k, available_col, "accession"])
        .with_columns(
            (pl.int_range(pl.len()).over(k) + 1).alias("version"),
            pl.col(available_col).alias("valid_from"),
            pl.col(available_col).shift(-1).over(k).alias("valid_to"),
        )
        .with_columns(pl.col("version").cast(pl.UInt32))
    )


def current_filings(
    filings: pl.DataFrame,
    ts: datetime,
    keys: Sequence[str] = ("series_id", "report_period"),
    available_col: str = "available_from",
) -> pl.DataFrame:
    """The version of every fund and period that was in force strictly before `ts`."""
    k = list(keys)
    visible = filings.filter(pl.col(available_col) < pl.lit(_as_utc(ts), dtype=pl.Datetime("us", "UTC")))
    return visible.sort([*k, available_col, "accession"]).group_by(k, maintain_order=True).last()
