from __future__ import annotations

from datetime import date

import polars as pl

from holdingsalpha.warehouse.identifiers import (
    build_cusip_ticker_map,
    detect_changes,
    detect_ticker_reuse,
    lookup_ticker,
)
from holdingsalpha.warehouse.schemas import validate

OBS = pl.DataFrame(
    {
        "cusip": ["A", "A", "A", "A", "B", "B", "C", "D", " d "],
        "ticker": ["fb", "FB", "META", "META", "XYZ", "XYZ", "ABC", "XYZ", "XYZ"],
        "date": [
            date(2020, 1, 1),
            date(2021, 1, 1),
            date(2022, 10, 28),
            date(2023, 1, 1),
            date(2010, 1, 1),
            date(2015, 6, 1),
            date(2020, 1, 1),
            date(2018, 3, 1),
            date(2019, 1, 1),
        ],
    }
)


def test_change_detection_finds_rename_only() -> None:
    changes = detect_changes(OBS)
    assert changes.to_dicts() == [
        {"cusip": "A", "date": date(2022, 10, 28), "previous_ticker": "FB", "new_ticker": "META"}
    ]


def test_intervals_collapse_repeated_observations() -> None:
    m = build_cusip_ticker_map(OBS).filter(pl.col("cusip") == "A")
    assert m.select("ticker", "valid_from", "valid_to").to_dicts() == [
        {"ticker": "FB", "valid_from": date(2020, 1, 1), "valid_to": date(2022, 10, 28)},
        {"ticker": "META", "valid_from": date(2022, 10, 28), "valid_to": None},
    ]


def test_map_matches_warehouse_schema() -> None:
    validate(build_cusip_ticker_map(OBS), "cusip_ticker")


def test_reused_ticker_is_split_by_cusip() -> None:
    m = build_cusip_ticker_map(OBS)
    keys = m.filter(pl.col("ticker") == "XYZ")["security_key"].to_list()
    assert sorted(keys) == ["XYZ#B", "XYZ#D"]
    assert m.filter(pl.col("ticker") == "ABC")["security_key"].to_list() == ["ABC"]
    reuse = detect_ticker_reuse(m)
    assert reuse["ticker"].unique().to_list() == ["XYZ"]
    assert reuse["cusip"].to_list() == ["B", "D"]


def test_overlap_flag() -> None:
    m = build_cusip_ticker_map(OBS)
    # B is still open (no valid_to) when D appears, so this is a conflict.
    assert detect_ticker_reuse(m)["overlaps"].all()
    clean = pl.DataFrame(
        {
            "cusip": ["B", "B", "D"],
            "ticker": ["XYZ", "OLD", "XYZ"],
            "date": [date(2010, 1, 1), date(2012, 1, 1), date(2018, 1, 1)],
        }
    )
    assert not detect_ticker_reuse(build_cusip_ticker_map(clean))["overlaps"].any()


def test_lookup_uses_only_past_observations() -> None:
    m = build_cusip_ticker_map(OBS)
    q = pl.DataFrame(
        {
            "cusip": ["A", "A", "A", "A", "Z"],
            "date": [date(2019, 12, 31), date(2020, 1, 1), date(2022, 10, 27), date(2022, 10, 28), date(2022, 1, 1)],
        }
    )
    out = lookup_ticker(m, q).sort("cusip", "date")
    assert out.filter(pl.col("cusip") == "A")["ticker"].to_list() == [None, "FB", "FB", "META"]
    assert out.filter(pl.col("cusip") == "Z")["ticker"].to_list() == [None]
