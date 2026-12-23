"""Parse the SEC Form 13F data sets (SUBMISSION, COVERPAGE, INFOTABLE) into polars frames.

Units of the VALUE column: the readme says that starting on January 3, 2023 market value
is reported rounded to the nearest dollar and that earlier filings reported thousands of
dollars. The rule here is by filing date. A filing dated on or after 2023-01-03 is taken
as dollars and an earlier one is multiplied by 1000 so that `value_usd` is always dollars.
An amendment filed after the cutoff for an older period follows the new rule because the
unit depends on the form version in force when it was filed.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from holdingsalpha.ingest._tsv import parse_sec_date, read_table, to_float
from holdingsalpha.warehouse.schemas import SCHEMAS

VALUE_DOLLAR_CUTOFF = date(2023, 1, 3)

SUBMISSION_COLS = ("ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK", "PERIODOFREPORT")
COVER_COLS = ("ACCESSION_NUMBER", "FILINGMANAGER_NAME", "ISAMENDMENT")
INFO_COLS = (
    "ACCESSION_NUMBER",
    "INFOTABLE_SK",
    "NAMEOFISSUER",
    "TITLEOFCLASS",
    "CUSIP",
    "FIGI",
    "VALUE",
    "SSHPRNAMT",
    "SSHPRNAMTTYPE",
    "PUTCALL",
    "INVESTMENTDISCRETION",
)


def value_multiplier(filing_date: pl.Expr) -> pl.Expr:
    """1 for filings on or after the cutoff and 1000 before it. Null dates are treated as old."""
    return pl.when(filing_date >= pl.lit(VALUE_DOLLAR_CUTOFF)).then(1.0).otherwise(1000.0)


def parse_filings(source: Path, acceptance: pl.DataFrame | None = None) -> pl.DataFrame:
    """Filings table: one row per 13F submission (holdings reports, notices and amendments)."""
    sub = read_table(source, "SUBMISSION", SUBMISSION_COLS)
    cover = read_table(source, "COVERPAGE", COVER_COLS)
    out = sub.join(cover, on="ACCESSION_NUMBER", how="left").select(
        pl.col("ACCESSION_NUMBER").alias("accession"),
        pl.col("CIK").alias("cik"),
        pl.col("FILINGMANAGER_NAME").alias("manager_name"),
        pl.col("SUBMISSIONTYPE").alias("sub_type"),
        parse_sec_date("PERIODOFREPORT").alias("report_period"),
        parse_sec_date("FILING_DATE").alias("filing_date"),
        pl.lit(None, dtype=SCHEMAS["thirteenf_filings"]["acceptance_time"]).alias("acceptance_time"),
        (pl.col("SUBMISSIONTYPE").str.ends_with("/A") | (pl.col("ISAMENDMENT") == "Y").fill_null(False)).alias(
            "is_amendment"
        ),
    )
    if acceptance is not None:
        times = acceptance.select("accession", pl.col("acceptance_time").alias("_acc"))
        out = (
            out.join(times, on="accession", how="left")
            .with_columns(pl.col("_acc").alias("acceptance_time"))
            .drop("_acc")
        )
    return out.select(list(SCHEMAS["thirteenf_filings"]))


def parse_holdings(source: Path) -> pl.DataFrame:
    """Holdings table from INFOTABLE with `value_usd` in dollars for every filing date."""
    sub = read_table(source, "SUBMISSION", ("ACCESSION_NUMBER", "FILING_DATE")).select(
        "ACCESSION_NUMBER", parse_sec_date("FILING_DATE").alias("_filed")
    )
    info = read_table(source, "INFOTABLE", INFO_COLS)
    return (
        info.join(sub, on="ACCESSION_NUMBER", how="left")
        .select(
            pl.col("ACCESSION_NUMBER").alias("accession"),
            pl.col("INFOTABLE_SK").alias("infotable_sk"),
            pl.col("NAMEOFISSUER").alias("issuer_name"),
            pl.col("TITLEOFCLASS").alias("title_of_class"),
            pl.col("CUSIP").str.strip_chars().str.to_uppercase().alias("cusip"),
            pl.col("FIGI").alias("figi"),
            (to_float("VALUE") * value_multiplier(pl.col("_filed"))).alias("value_usd"),
            to_float("SSHPRNAMT").alias("shares"),
            pl.col("SSHPRNAMTTYPE").alias("share_type"),
            pl.col("PUTCALL").alias("put_call"),
            pl.col("INVESTMENTDISCRETION").alias("discretion"),
        )
        .select(list(SCHEMAS["thirteenf_holdings"]))
    )
