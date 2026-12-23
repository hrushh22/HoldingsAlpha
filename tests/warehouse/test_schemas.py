from __future__ import annotations

import polars as pl
import pytest

from holdingsalpha.warehouse.schemas import NOT_NULL, SCHEMAS, SchemaError, empty, validate


@pytest.mark.parametrize("table", sorted(SCHEMAS))
def test_empty_frames_validate(table: str) -> None:
    validate(empty(table), table)


def test_every_table_has_not_null_columns_in_schema() -> None:
    assert set(NOT_NULL) == set(SCHEMAS)
    for table, cols in NOT_NULL.items():
        assert set(cols) <= set(SCHEMAS[table])


def test_wrong_dtype_missing_and_extra_columns_are_reported() -> None:
    df = empty("macro").with_columns(pl.col("value").cast(pl.String)).drop("series_id").with_columns(extra=pl.lit(1))
    with pytest.raises(SchemaError) as info:
        validate(df, "macro")
    msg = str(info.value)
    assert "missing column series_id" in msg
    assert "column value has dtype" in msg
    assert "unexpected column extra" in msg
    validate(empty("macro").with_columns(extra=pl.lit(1)), "macro", allow_extra=True)


def test_null_keys_are_rejected() -> None:
    df = pl.DataFrame({"date": [None], "series_id": ["X"], "value": [1.0]}, schema=SCHEMAS["macro"])
    with pytest.raises(SchemaError, match="nulls"):
        validate(df, "macro")


def test_unknown_table() -> None:
    with pytest.raises(SchemaError):
        validate(pl.DataFrame(), "nope")
