from __future__ import annotations

import zipfile
from datetime import date
from pathlib import Path

import polars as pl

from holdingsalpha.ingest.thirteenf import VALUE_DOLLAR_CUTOFF, parse_filings, parse_holdings, value_multiplier
from holdingsalpha.warehouse.schemas import validate

SRC = Path(__file__).resolve().parents[1] / "fixtures" / "thirteenf"


def test_filings() -> None:
    f = validate(parse_filings(SRC), "thirteenf_filings").sort("accession")
    assert f.height == 5
    amend = f.filter(pl.col("accession") == "0002000002-23-000003").row(0, named=True)
    assert amend["is_amendment"] is True
    assert amend["manager_name"] == "New Partners LLC"
    assert amend["report_period"] == date(2022, 12, 31)
    assert amend["filing_date"] == date(2023, 3, 20)
    assert f.filter(pl.col("accession") == "0002000001-22-000001")["is_amendment"][0] is False


def test_value_units_switch_on_filing_date() -> None:
    assert date(2023, 1, 3) == VALUE_DOLLAR_CUTOFF
    h = validate(parse_holdings(SRC), "thirteenf_holdings")
    by_acc = {r["accession"]: r["value_usd"] for r in h.iter_rows(named=True)}
    assert by_acc["0002000001-22-000001"] == 1_500_000.0  # filed 2022, thousands
    assert by_acc["0002000002-23-000002"] == 1_500_000.0  # filed 2023-02, dollars
    assert by_acc["0002000002-23-000003"] == 1_600_000.0  # amendment filed 2023-03, dollars
    assert by_acc["0002000003-23-000004"] == 2_500.0  # filed exactly on 2023-01-03, dollars


def test_multiplier_boundary() -> None:
    df = pl.DataFrame({"d": [date(2023, 1, 2), date(2023, 1, 3), None]}, schema={"d": pl.Date})
    assert df.select(value_multiplier(pl.col("d")).alias("m"))["m"].to_list() == [1000.0, 1.0, 1000.0]


def test_holding_fields() -> None:
    h = parse_holdings(SRC).filter(pl.col("accession") == "0002000003-23-000004").row(0, named=True)
    assert h["cusip"] == "594918104" and h["put_call"] == "Call" and h["figi"] is None
    assert h["shares"] == 20.0 and h["share_type"] == "SH" and h["discretion"] == "SOLE"


def test_reads_from_a_zip(tmp_path: Path) -> None:
    z = tmp_path / "2023q1_form13f.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for p in SRC.glob("*.tsv"):
            zf.write(p, p.name)
    assert parse_holdings(z).equals(parse_holdings(SRC))
