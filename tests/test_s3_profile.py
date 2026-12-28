"""Profile of a tiny made-up month where every answer can be worked out by hand."""

import duckdb
import numpy as np
import pytest

from steps.s3_profile import build_profile, profiles_table

COLUMNS = ("VendorID, tpep_pickup_datetime, tpep_dropoff_datetime, passenger_count, trip_distance, "
           "RatecodeID, PULocationID, DOLocationID, payment_type, fare_amount, tip_amount, total_amount")
ROWS = [
    # a normal night trip of 10 minutes, then an exact copy of it
    "(1, '2024-01-01 02:00', '2024-01-01 02:10', 1, 2.0, 1, 10, 20, 1, 10.0, 2.0, 12.0)",
    "(1, '2024-01-01 02:00', '2024-01-01 02:10', 1, 2.0, 1, 10, 20, 1, 10.0, 2.0, 12.0)",
    # negative money, zero distance, zero passengers, unknown pickup zone
    "(2, '2024-01-02 12:00', '2024-01-02 12:10', 0, 0.0, 1, 999, 20, 2, -5.0, 0.0, -5.0)",
    # ends before it starts, outside the month, no passenger count, total 1.00 too high
    "(2, '2024-02-01 12:00', '2024-02-01 11:50', NULL, 4.0, 1, 10, 999, 1, 20.0, 0.0, 21.0)",
    # 100 miles in 30 minutes; total is 0.01 off, which is still allowed
    "(2, '2024-01-03 12:00', '2024-01-03 12:30', 2, 100.0, 1, 10, 20, 1, 30.0, 0.0, 30.01)",
]


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute(f"CREATE TEMP TABLE t AS SELECT * REPLACE (tpep_pickup_datetime::TIMESTAMP AS "
                f"tpep_pickup_datetime, tpep_dropoff_datetime::TIMESTAMP AS tpep_dropoff_datetime) "
                f"FROM (VALUES {', '.join(ROWS)}) v({COLUMNS})")
    return con


def test_values_worked_out_by_hand(con):
    expected = {
        "rows": 5, "rows_per_day": 5 / 31, "days_missing": 28,
        "null_passenger_count": 0.2, "null_fare_amount": 0,
        "negative_fare": 0.2, "negative_total": 0.2, "zero_distance": 0.2,
        "dropoff_before_pickup": 0.2, "pickup_outside_month": 0.2, "speed_over_100": 0.2,
        "zero_passengers": 0.2, "bad_pickup_zone": 0.2, "bad_dropoff_zone": 0.2,
        "total_mismatch": 0.2, "night_share": 0.4, "duplicate_share": 0.2,
        "p50_trip_distance": 2, "p50_fare_amount": 10, "p95_fare_amount": 28,
        "p50_duration_min": 10, "share_vendorid_1": 0.4, "share_vendorid_2": 0.6,
        "share_payment_type_1": 0.8,
        "min_fare_amount": -5, "max_fare_amount": 30, "mean_fare_amount": 13,
        "distinct_fare_amount": 4, "top_share_fare_amount": 0.4,
        "std_fare_amount": np.std([10, 10, -5, 20, 30]),
    }
    profile = build_profile("t", "2024-01", con)
    assert {name: profile[name] for name in expected} == pytest.approx(expected)


def test_absent_column_is_empty_and_absent_code_is_zero(con):
    full = build_profile("t", "2024-01", con)
    con.execute("CREATE TEMP TABLE u AS SELECT * EXCLUDE (trip_distance) FROM t WHERE VendorID = 1")
    table = profiles_table({"2024-01": full, "2024-02": build_profile("u", "2024-02", con)})
    assert table.loc["2024-02", "share_vendorid_2"] == 0
    for metric in ("null_trip_distance", "zero_distance", "speed_over_100", "p50_trip_distance"):
        assert np.isnan(table.loc["2024-02", metric])


def test_empty_column_still_has_a_null_share(con):
    con.execute("UPDATE t SET payment_type = NULL")
    profile = build_profile("t", "2024-01", con)
    assert profile["null_payment_type"] == 1
    assert profile["distinct_payment_type"] == 0


def test_file_and_table_give_the_same_profile(con, tmp_path):
    con.execute(f"COPY t TO '{tmp_path / 't.parquet'}' (FORMAT parquet)")
    assert build_profile(tmp_path / "t.parquet", "2024-01") == build_profile("t", "2024-01", con)


def test_2026_is_locked(con):
    with pytest.raises(PermissionError):
        build_profile("t", "2026-01", con)
