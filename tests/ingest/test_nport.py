from __future__ import annotations

import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from holdingsalpha.ingest.nport import parse_filings, parse_funds, parse_positions, value_usd_expr
from holdingsalpha.warehouse.schemas import validate

SRC = Path(__file__).resolve().parents[1] / "fixtures" / "nport"


def test_filings_drops_notices_and_flags_amendments() -> None:
    f = validate(parse_filings(SRC), "filings").sort("accession")
    assert f["accession"].to_list() == ["0001000001-24-000010", "0001000001-24-000011", "0001000002-24-000020"]
    assert f["is_amendment"].to_list() == [False, True, False]
    assert f["series_id"].to_list() == ["S000000001", "S000000001", "S000000002"]
    assert f["report_period"].to_list() == [date(2023, 12, 31)] * 3
    assert f["filing_date"][0] == date(2024, 2, 28)
    assert f["cik"][2] == "0001000002"
    assert f["acceptance_time"].null_count() == 3


def test_acceptance_times_can_be_attached() -> None:
    acc = pl.DataFrame(
        {"accession": ["0001000001-24-000010"], "acceptance_time": [datetime(2024, 2, 28, 14, 5, 33, tzinfo=UTC)]},
        schema={"accession": pl.String, "acceptance_time": pl.Datetime("us", "UTC")},
    )
    f = validate(parse_filings(SRC, acc), "filings")
    got = f.filter(pl.col("accession") == "0001000001-24-000010")["acceptance_time"][0]
    assert got == datetime(2024, 2, 28, 14, 5, 33, tzinfo=UTC)
    assert f["acceptance_time"].null_count() == 2


def test_funds() -> None:
    f = validate(parse_funds(SRC), "funds").sort("accession")
    assert f.height == 4
    first = f.row(0, named=True)
    assert first["series_name"] == "Alpha 500 Index"
    assert first["net_assets"] == 1000.0
    assert first["registrant_name"] == "Alpha Index Trust"
    assert f["net_assets"].null_count() == 1


def test_positions_identifiers_and_value() -> None:
    p = validate(parse_positions(SRC), "positions")
    assert p.height == 7
    by_id = {r["holding_id"]: r for r in p.iter_rows(named=True)}
    assert by_id["1000000001"]["ticker"] == "AAPL"
    assert by_id["1000000001"]["isin"] == "US0378331005"
    assert by_id["1000000002"]["ticker"] == "MSFT"  # upper-cased
    assert by_id["1000000006"]["ticker"] == "TM" and by_id["1000000006"]["isin"] == "US8923313071"
    assert by_id["1000000003"]["ticker"] is None
    assert by_id["1000000001"]["series_id"] == "S000000001"
    assert by_id["1000000001"]["pct_net_assets"] == 19.0
    assert by_id["1000000001"]["units"] == "NS" and by_id["1000000003"]["units"] == "PA"
    assert by_id["1000000001"]["asset_category"] == "EC" and by_id["1000000001"]["issuer_category"] == "CORP"
    assert by_id["1000000007"]["payoff_profile"] == "Short"
    # 2,250,000 yen at 150 yen per dollar
    assert by_id["1000000006"]["value_usd"] == pytest.approx(15000.0)
    assert by_id["1000000001"]["value_usd"] == 190000.0


def test_value_usd_rule_edge_cases() -> None:
    df = pl.DataFrame(
        {
            "CURRENCY_CODE": ["USD", "EUR", None, "EUR", "EUR"],
            "CURRENCY_VALUE": ["100", "110", "50", "10", "7"],
            "EXCHANGE_RATE": ["1.0", "1.1", "", "0", "x"],
        }
    )
    out = df.select(value_usd_expr())["CURRENCY_VALUE"].to_list()
    assert out == pytest.approx([100.0, 100.0, 50.0, 10.0, 7.0])


def test_reads_from_a_zip(tmp_path: Path) -> None:
    z = tmp_path / "2024q1_nport.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for p in SRC.glob("*.tsv"):
            zf.write(p, f"{p.name}")
    assert parse_positions(z).equals(parse_positions(SRC))
    assert parse_filings(z).equals(parse_filings(SRC))
