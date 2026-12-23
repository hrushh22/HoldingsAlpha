"""Polars schemas for every warehouse table and a validator."""

from __future__ import annotations

import polars as pl
from polars._typing import PolarsDataType

UTC_TS = pl.Datetime("us", "UTC")


def _schema(cols: dict[str, PolarsDataType]) -> pl.Schema:
    return pl.Schema(cols)


SCHEMAS: dict[str, pl.Schema] = {
    "filings": _schema(
        {
            "accession": pl.String,
            "cik": pl.String,
            "series_id": pl.String,
            "report_period": pl.Date,
            "filing_date": pl.Date,
            "acceptance_time": UTC_TS,
            "sub_type": pl.String,
            "is_amendment": pl.Boolean,
        }
    ),
    "funds": _schema(
        {
            "accession": pl.String,
            "series_id": pl.String,
            "series_name": pl.String,
            "registrant_name": pl.String,
            "net_assets": pl.Float64,
            "total_assets": pl.Float64,
        }
    ),
    "positions": _schema(
        {
            "accession": pl.String,
            "series_id": pl.String,
            "holding_id": pl.String,
            "issuer_name": pl.String,
            "cusip": pl.String,
            "isin": pl.String,
            "ticker": pl.String,
            "balance": pl.Float64,
            "units": pl.String,
            "currency_code": pl.String,
            "value_usd": pl.Float64,
            "pct_net_assets": pl.Float64,
            "asset_category": pl.String,
            "issuer_category": pl.String,
            "payoff_profile": pl.String,
        }
    ),
    "thirteenf_filings": _schema(
        {
            "accession": pl.String,
            "cik": pl.String,
            "manager_name": pl.String,
            "sub_type": pl.String,
            "report_period": pl.Date,
            "filing_date": pl.Date,
            "acceptance_time": UTC_TS,
            "is_amendment": pl.Boolean,
        }
    ),
    "thirteenf_holdings": _schema(
        {
            "accession": pl.String,
            "infotable_sk": pl.String,
            "issuer_name": pl.String,
            "title_of_class": pl.String,
            "cusip": pl.String,
            "figi": pl.String,
            "value_usd": pl.Float64,
            "shares": pl.Float64,
            "share_type": pl.String,
            "put_call": pl.String,
            "discretion": pl.String,
        }
    ),
    "cusip_ticker": _schema(
        {
            "cusip": pl.String,
            "ticker": pl.String,
            "valid_from": pl.Date,
            "valid_to": pl.Date,
            "security_key": pl.String,
        }
    ),
    "prices": _schema(
        {
            "ticker": pl.String,
            "date": pl.Date,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        }
    ),
    "implied_prices": _schema(
        {
            "cusip": pl.String,
            "ticker": pl.String,
            "report_period": pl.Date,
            "implied_price": pl.Float64,
            "n_funds": pl.UInt32,
            "total_value_usd": pl.Float64,
        }
    ),
    "factors": _schema(
        {
            "date": pl.Date,
            "mkt_rf": pl.Float64,
            "smb": pl.Float64,
            "hml": pl.Float64,
            "rmw": pl.Float64,
            "cma": pl.Float64,
            "rf": pl.Float64,
            "mom": pl.Float64,
        }
    ),
    "macro": _schema({"date": pl.Date, "series_id": pl.String, "value": pl.Float64}),
}

# Columns that must never be null in each table.
NOT_NULL: dict[str, tuple[str, ...]] = {
    "filings": ("accession", "report_period", "filing_date"),
    "funds": ("accession",),
    "positions": ("accession", "holding_id"),
    "thirteenf_filings": ("accession", "report_period", "filing_date"),
    "thirteenf_holdings": ("accession", "infotable_sk"),
    "cusip_ticker": ("cusip", "ticker", "valid_from", "security_key"),
    "prices": ("ticker", "date"),
    "implied_prices": ("cusip", "report_period", "implied_price"),
    "factors": ("date",),
    "macro": ("date", "series_id"),
}


class SchemaError(ValueError):
    """Raised when a frame does not match its warehouse schema."""


def validate(df: pl.DataFrame, table: str, *, allow_extra: bool = False) -> pl.DataFrame:
    """Check column names, dtypes and non-null keys and return the frame unchanged."""
    if table not in SCHEMAS:
        raise SchemaError(f"unknown table {table!r}")
    expected = SCHEMAS[table]
    problems: list[str] = []
    actual = df.schema
    for name, dtype in expected.items():
        if name not in actual:
            problems.append(f"missing column {name}")
        elif actual[name] != dtype:
            problems.append(f"column {name} has dtype {actual[name]} but expected {dtype}")
    if not allow_extra:
        problems.extend(f"unexpected column {name}" for name in actual if name not in expected)
    for name in NOT_NULL[table]:
        if name in actual and df[name].null_count() > 0:
            problems.append(f"column {name} has {df[name].null_count()} nulls")
    if problems:
        raise SchemaError(f"table {table}: " + "; ".join(problems))
    return df


def empty(table: str) -> pl.DataFrame:
    """Return an empty frame with the schema of a warehouse table."""
    return pl.DataFrame(schema=SCHEMAS[table])
