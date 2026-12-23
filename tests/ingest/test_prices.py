from __future__ import annotations

import math
import shutil
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from holdingsalpha.ingest.nport import parse_filings, parse_positions
from holdingsalpha.ingest.prices import (
    StooqFolderLoader,
    coverage_by_year,
    implied_prices,
    parse_stooq,
    survivorship_report,
)
from holdingsalpha.warehouse.schemas import validate

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def test_parse_stooq_bulk_layout() -> None:
    df = validate(parse_stooq((FIX / "stooq_aapl.us.txt").read_text()), "prices")
    assert df["ticker"].unique().to_list() == ["AAPL"]
    assert df["date"].to_list() == [date(2023, 12, 28), date(2023, 12, 29), date(2024, 1, 2)]
    assert df["close"][2] == 185.64 and df["volume"][1] == 42672000.0


def test_parse_stooq_web_layout_needs_a_ticker() -> None:
    text = (FIX / "stooq_web.csv").read_text()
    df = validate(parse_stooq(text, ticker="msft"), "prices")
    assert df["ticker"].to_list() == ["MSFT", "MSFT"]
    assert df["date"][0] == date(2023, 12, 28)
    with pytest.raises(ValueError):
        parse_stooq(text)


def test_folder_loader_reads_only_files_in_the_folder(tmp_path: Path) -> None:
    sub = tmp_path / "data" / "daily" / "us"
    sub.mkdir(parents=True)
    shutil.copy(FIX / "stooq_aapl.us.txt", sub / "aapl.us.txt")
    shutil.copy(FIX / "stooq_web.csv", tmp_path / "msft.csv")
    loader = StooqFolderLoader(tmp_path)
    df = loader.load()
    assert sorted(df["ticker"].unique().to_list()) == ["AAPL", "MSFT"]
    assert loader.load(["aapl"])["ticker"].unique().to_list() == ["AAPL"]
    assert StooqFolderLoader(tmp_path / "empty").load().height == 0
    assert StooqFolderLoader.ticker_from_name(Path("brk-b.us.txt")) == "BRK-B"


def _implied() -> pl.DataFrame:
    src = FIX / "nport"
    return implied_prices(parse_positions(src), parse_filings(src))


def test_implied_prices_use_long_share_equity_only() -> None:
    imp = validate(_implied(), "implied_prices")
    by = {r["cusip"]: r for r in imp.iter_rows(named=True)}
    assert set(by) == {"037833100", "594918104", "892331307"}  # no bond, no future
    assert by["037833100"]["implied_price"] == pytest.approx(190.0)
    assert by["037833100"]["n_funds"] == 3
    assert by["037833100"]["ticker"] == "AAPL"
    assert by["037833100"]["total_value_usd"] == pytest.approx(418000.0)
    assert by["892331307"]["implied_price"] == pytest.approx(150.0)  # yen converted before dividing
    assert by["594918104"]["implied_price"] == pytest.approx(375.0)


def test_survivorship_report_against_daily_closes() -> None:
    closes = parse_stooq((FIX / "stooq_aapl.us.txt").read_text())
    rep = survivorship_report(_implied(), closes)
    assert rep.height == 1
    row = rep.row(0, named=True)
    assert row["report_period"] == date(2023, 12, 31)
    assert row["n_securities"] == 3 and row["n_with_close"] == 1
    assert row["count_coverage"] == pytest.approx(1 / 3)
    assert row["value_coverage"] == pytest.approx(418000.0 / (418000.0 + 187500.0 + 15000.0))
    assert row["median_abs_log_diff"] == pytest.approx(abs(math.log(190.0 / 192.53)))
    yearly = coverage_by_year(rep)
    assert yearly["year"].to_list() == [2023]


def test_close_outside_the_gap_is_not_matched() -> None:
    closes = parse_stooq((FIX / "stooq_aapl.us.txt").read_text()).filter(pl.col("date") == date(2023, 12, 28))
    rep = survivorship_report(_implied(), closes, max_gap_days=3)
    assert rep["n_with_close"][0] == 1
    rep0 = survivorship_report(_implied(), closes, max_gap_days=2)
    assert rep0["n_with_close"][0] == 0
