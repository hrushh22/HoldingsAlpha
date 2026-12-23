"""Parse the quarterly SEC Form N-PORT data sets into normalised polars frames.

Table and column names follow the official N-PORT data sets readme. Each table is a tab
separated file inside the quarterly zip. Dates use the DD-MON-YYYY format. The data sets
carry the filing date but no acceptance time, so `acceptance_time` is null unless the
caller passes a frame of acceptance times from the EDGAR submissions API.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from holdingsalpha.ingest._tsv import parse_sec_date, read_table, to_float
from holdingsalpha.warehouse.schemas import SCHEMAS

SUBMISSION_COLS = ("ACCESSION_NUMBER", "FILING_DATE", "SUB_TYPE", "REPORT_DATE")
REGISTRANT_COLS = ("ACCESSION_NUMBER", "CIK", "REGISTRANT_NAME")
INFO_COLS = ("ACCESSION_NUMBER", "SERIES_NAME", "SERIES_ID", "TOTAL_ASSETS", "NET_ASSETS")
HOLDING_COLS = (
    "ACCESSION_NUMBER",
    "HOLDING_ID",
    "ISSUER_NAME",
    "ISSUER_CUSIP",
    "BALANCE",
    "UNIT",
    "CURRENCY_CODE",
    "CURRENCY_VALUE",
    "EXCHANGE_RATE",
    "PERCENTAGE",
    "PAYOFF_PROFILE",
    "ASSET_CAT",
    "ISSUER_TYPE",
)
IDENTIFIER_COLS = ("HOLDING_ID", "IDENTIFIER_ISIN", "IDENTIFIER_TICKER")

_SUB_TYPES = ("NPORT-P", "NPORT-P/A")


def _filings(source: Path, acceptance: pl.DataFrame | None) -> pl.DataFrame:
    sub = read_table(source, "SUBMISSION", SUBMISSION_COLS).filter(pl.col("SUB_TYPE").is_in(_SUB_TYPES))
    reg = read_table(source, "REGISTRANT", REGISTRANT_COLS)
    info = read_table(source, "FUND_REPORTED_INFO", INFO_COLS)
    out = (
        sub.join(reg.select("ACCESSION_NUMBER", "CIK"), on="ACCESSION_NUMBER", how="left")
        .join(info.select("ACCESSION_NUMBER", "SERIES_ID"), on="ACCESSION_NUMBER", how="left")
        .select(
            pl.col("ACCESSION_NUMBER").alias("accession"),
            pl.col("CIK").alias("cik"),
            pl.col("SERIES_ID").alias("series_id"),
            parse_sec_date("REPORT_DATE").alias("report_period"),
            parse_sec_date("FILING_DATE").alias("filing_date"),
            pl.lit(None, dtype=SCHEMAS["filings"]["acceptance_time"]).alias("acceptance_time"),
            pl.col("SUB_TYPE").alias("sub_type"),
            pl.col("SUB_TYPE").str.ends_with("/A").alias("is_amendment"),
        )
    )
    if acceptance is not None:
        times = acceptance.select("accession", pl.col("acceptance_time").alias("_acc"))
        out = (
            out.join(times, on="accession", how="left")
            .with_columns(pl.col("_acc").alias("acceptance_time"))
            .drop("_acc")
        )
    return out.select(list(SCHEMAS["filings"]))


def parse_filings(source: Path, acceptance: pl.DataFrame | None = None) -> pl.DataFrame:
    """Filings table: one row per N-PORT submission.

    `acceptance` is an optional frame with `accession` and `acceptance_time` (UTC) such
    as the output of `SecClient.filing_index`.
    """
    return _filings(Path(source), acceptance)


def parse_funds(source: Path) -> pl.DataFrame:
    """Funds table: series name and net assets as reported in each filing."""
    info = read_table(source, "FUND_REPORTED_INFO", INFO_COLS)
    reg = read_table(source, "REGISTRANT", REGISTRANT_COLS)
    return (
        info.join(reg.select("ACCESSION_NUMBER", "REGISTRANT_NAME"), on="ACCESSION_NUMBER", how="left")
        .select(
            pl.col("ACCESSION_NUMBER").alias("accession"),
            pl.col("SERIES_ID").alias("series_id"),
            pl.col("SERIES_NAME").alias("series_name"),
            pl.col("REGISTRANT_NAME").alias("registrant_name"),
            to_float("NET_ASSETS").alias("net_assets"),
            to_float("TOTAL_ASSETS").alias("total_assets"),
        )
        .select(list(SCHEMAS["funds"]))
    )


def value_usd_expr() -> pl.Expr:
    """Position value in US dollars.

    The readme lists CURRENCY_VALUE (value in the holding currency) and EXCHANGE_RATE
    (currency units per dollar, empty for dollar holdings). A holding is taken as
    dollar valued when its currency is USD or no exchange rate is given.
    """
    value = to_float("CURRENCY_VALUE")
    rate = to_float("EXCHANGE_RATE")
    is_usd = pl.col("CURRENCY_CODE").is_null() | (pl.col("CURRENCY_CODE") == "USD") | rate.is_null() | (rate == 0)
    return pl.when(is_usd).then(value).otherwise(value / rate)


def parse_positions(source: Path) -> pl.DataFrame:
    """Positions table: one row per reported holding with identifiers attached."""
    holdings = read_table(source, "FUND_REPORTED_HOLDING", HOLDING_COLS)
    info = read_table(source, "FUND_REPORTED_INFO", ("ACCESSION_NUMBER", "SERIES_ID"))
    ids = (
        read_table(source, "IDENTIFIERS", IDENTIFIER_COLS)
        .group_by("HOLDING_ID")
        .agg(pl.col("IDENTIFIER_ISIN").drop_nulls().first(), pl.col("IDENTIFIER_TICKER").drop_nulls().first())
    )
    return (
        holdings.join(info, on="ACCESSION_NUMBER", how="left")
        .join(ids, on="HOLDING_ID", how="left")
        .select(
            pl.col("ACCESSION_NUMBER").alias("accession"),
            pl.col("SERIES_ID").alias("series_id"),
            pl.col("HOLDING_ID").alias("holding_id"),
            pl.col("ISSUER_NAME").alias("issuer_name"),
            pl.col("ISSUER_CUSIP").str.strip_chars().str.to_uppercase().alias("cusip"),
            pl.col("IDENTIFIER_ISIN").alias("isin"),
            pl.col("IDENTIFIER_TICKER").str.strip_chars().str.to_uppercase().alias("ticker"),
            to_float("BALANCE").alias("balance"),
            pl.col("UNIT").alias("units"),
            pl.col("CURRENCY_CODE").alias("currency_code"),
            value_usd_expr().alias("value_usd"),
            to_float("PERCENTAGE").alias("pct_net_assets"),
            pl.col("ASSET_CAT").alias("asset_category"),
            pl.col("ISSUER_TYPE").alias("issuer_category"),
            pl.col("PAYOFF_PROFILE").alias("payoff_profile"),
        )
        .select(list(SCHEMAS["positions"]))
    )
