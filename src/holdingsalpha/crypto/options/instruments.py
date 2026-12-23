"""Parsing of Deribit option instrument names such as BTC-26MAR27-82000-C."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime

MS_PER_YEAR = 365.0 * 86_400_000.0
EXPIRY_HOUR_UTC = 8

_MONTHS = {
    m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])
}
_NAME = re.compile(r"^([A-Z0-9_]+)-(\d{1,2})([A-Z]{3})(\d{2})-(\d+(?:d\d+)?)-([CP])$")


@dataclass(frozen=True)
class Instrument:
    """A parsed Deribit option."""

    name: str
    currency: str
    expiry: datetime
    strike: float
    is_call: bool

    @property
    def expiry_ms(self) -> int:
        return int(self.expiry.timestamp() * 1000)

    def year_fraction(self, snapshot_ms: float) -> float:
        return year_fraction(self.expiry, snapshot_ms)


def parse_instrument(name: str) -> Instrument:
    """Parse an option name. Deribit writes a decimal point in a strike as the letter d."""
    m = _NAME.match(name)
    if m is None:
        raise ValueError(f"not a Deribit option name: {name!r}")
    cur, day, mon, yy, strike, cp = m.groups()
    if mon not in _MONTHS:
        raise ValueError(f"unknown month in {name!r}")
    expiry = datetime(2000 + int(yy), _MONTHS[mon], int(day), EXPIRY_HOUR_UTC, tzinfo=UTC)
    return Instrument(name, cur, expiry, float(strike.replace("d", ".")), cp == "C")


def year_fraction(expiry: datetime, snapshot_ms: float) -> float:
    """Years from a snapshot in milliseconds to expiry on a 365 day year. Negative after expiry."""
    return (expiry.timestamp() * 1000.0 - snapshot_ms) / MS_PER_YEAR
