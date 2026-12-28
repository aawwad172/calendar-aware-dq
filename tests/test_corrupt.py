"""Each kind of damage does what its name says, on a tiny made-up month."""

import duckdb
import pytest

from experiments.corrupt import corrupt, days_to_drop, load_original, scenarios
from steps.s1_load import load_config

MONTH = "2024-01"
CHANGES = {  # error: (column, value before -> value after)
    "null_fare": ("fare_amount", None), "km": ("trip_distance", 2 * 1.609344),
    "cents": ("fare_amount", 1000.0), "negative": ("fare_amount", -10.0),
    "bad_zone": ("PULocationID", 999), "remap_code": ("payment_type", 2),
}


@pytest.fixture
def con(tmp_path):
    con = duckdb.connect()
    con.execute(f"""COPY (SELECT i AS id, TIMESTAMP '2024-01-01' + INTERVAL (i % 31) DAY AS tpep_pickup_datetime,
        TIMESTAMP '2024-01-01' + INTERVAL (i % 31) DAY + INTERVAL 10 MINUTE AS tpep_dropoff_datetime,
        2.0 AS trip_distance, 10.0 AS fare_amount, 5 AS PULocationID, 1 AS payment_type
        FROM range(3100) r(i)) TO '{tmp_path / 'm.parquet'}' (FORMAT parquet)""")
    load_original(tmp_path / "m.parquet", con)
    return con


def changed(con, condition):
    """Rows of the damaged copy that meet a condition."""
    return con.execute(f"SELECT count(*) FROM damaged WHERE {condition}").fetchone()[0]


def test_35_scenarios():
    assert len(scenarios(load_config())) == 35


@pytest.mark.parametrize("error", CHANGES)
def test_only_selected_rows_change(con, error):
    column, after = CHANGES[error]
    before = {"null_fare": 10, "cents": 10, "negative": 10, "km": 2, "bad_zone": 5, "remap_code": 1}[error]
    share = corrupt(error, 0.10, MONTH, 42, con)
    assert changed(con, "true") == 3100
    test = f"{column} IS NULL" if after is None else f"abs({column} - ({after})) < 1e-9"
    assert changed(con, test) == round(share * 3100) > 0
    assert changed(con, f"{column} = {before}") == 3100 - round(share * 3100)


def test_swap_and_shifts(con):
    selected = round(corrupt("swap", 0.5, MONTH, 42, con) * 3100)
    assert changed(con, "fare_amount = 2 AND trip_distance = 10") == selected
    corrupt("shift_hour", 0.5, MONTH, 42, con)
    assert changed(con, "hour(tpep_pickup_datetime) = 1 AND hour(tpep_dropoff_datetime) = 1") == selected
    corrupt("shift_month", 0.5, MONTH, 42, con)
    assert changed(con, "month(tpep_pickup_datetime) = 2") == selected


def test_duplicate_drop_days_and_columns(con):
    selected = round(corrupt("duplicate", 0.1, MONTH, 42, con) * 3100)
    assert changed(con, "true") == 3100 + selected
    assert con.execute("SELECT count(*) FROM (SELECT DISTINCT * FROM damaged)").fetchone()[0] == 3100
    corrupt("drop_days", 0.1, MONTH, 42, con)
    assert con.execute("SELECT max(day(tpep_pickup_datetime)) FROM damaged").fetchone()[0] == 28
    corrupt("drop_column", None, MONTH, 42, con)
    assert "trip_distance" not in [r[0] for r in con.execute("DESCRIBE damaged").fetchall()]
    corrupt("rename_column", None, MONTH, 42, con)
    assert "distance" in [r[0] for r in con.execute("DESCRIBE damaged").fetchall()]


def test_days_to_drop():
    assert [days_to_drop(s, MONTH) for s in (0.01, 0.10, 0.50)] == [1, 3, 16]
