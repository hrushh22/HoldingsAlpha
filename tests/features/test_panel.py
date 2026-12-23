from datetime import date

import polars as pl

from holdingsalpha.features import build_panel


def _inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = [
        ("a1", "S1", date(2024, 1, 31), date(2024, 3, 20), "NPORT-P"),
        ("a2", "S1", date(2024, 3, 31), date(2024, 5, 20), "NPORT-P"),
        ("a3", "S2", date(2024, 3, 31), date(2024, 5, 21), "NPORT-P"),
        ("a4", "S3", date(2020, 3, 31), date(2024, 5, 21), "NPORT-P"),
    ]
    f = pl.DataFrame(rows, schema=["accession", "series_id", "report_period", "filing_date", "sub_type"], orient="row")
    f = f.with_columns(pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("acceptance_time"))
    pos = pl.DataFrame(
        {
            "accession": ["a1", "a2", "a2", "a3", "a4", "a3"],
            "series_id": ["S1", "S1", "S1", "S2", "S3", "S2"],
            "cusip": ["X", "X", "X", "Y", "Z", None],
            "balance": [5.0, 10.0, 2.0, 7.0, 1.0, 3.0],
            "units": ["NS"] * 6,
            "value_usd": [50.0, 100.0, 20.0, 70.0, 10.0, 30.0],
        }
    )
    return f, pos


def test_latest_report_in_quarter_and_duplicate_lines_summed() -> None:
    p = build_panel(*_inputs())
    row = p.filter((pl.col("fund") == "S1") & (pl.col("period") == date(2024, 3, 31)))
    assert row["shares"].to_list() == [12.0]
    assert p.filter(pl.col("fund") == "S2").height == 1


def test_min_funds_drops_stale_quarters() -> None:
    p = build_panel(*_inputs(), min_funds=2)
    assert p["period"].unique().to_list() == [date(2024, 3, 31)]


def test_available_from_after_filing() -> None:
    p = build_panel(*_inputs())
    s1 = p.filter((pl.col("fund") == "S1") & (pl.col("period") == date(2024, 3, 31)))
    assert s1["available_from"].dt.date()[0] > date(2024, 5, 20)
