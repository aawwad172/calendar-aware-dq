"""Step 3: turn one month of trips into one row of numbers, the profile."""

import json
from calendar import monthrange
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from steps.s1_load import ROOT, _check_lock, list_months, load_config, month_path
from steps.s2_schema import column_families, relation

FEES = ["fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge",
        "congestion_surcharge", "airport_fee", "cbd_congestion_fee"]
NUMERIC = ["vendorid", "passenger_count", "trip_distance", "ratecodeid", "pulocationid",
           "dolocationid", "payment_type", "total_amount", *FEES]
TIMES = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]
NULL_CHECKED = ["passenger_count", "trip_distance", "fare_amount", "total_amount", "payment_type",
                "pulocationid", "dolocationid", "congestion_surcharge", "airport_fee",
                "cbd_congestion_fee"]
CODES = ["vendorid", "ratecodeid", "payment_type"]

PICKUP, DROPOFF = TIMES
SECONDS = f"(epoch({DROPOFF}) - epoch({PICKUP}))"
ZONES = "(SELECT LocationID FROM zones)"

# metric: (columns it needs, condition). The metric is the share of rows where it is true.
RULES = {
    "negative_fare": (["fare_amount"], "fare_amount < 0"),
    "negative_total": (["total_amount"], "total_amount < 0"),
    "zero_distance": (["trip_distance"], "trip_distance = 0"),
    "dropoff_before_pickup": (TIMES, f"{DROPOFF} < {PICKUP}"),
    "pickup_outside_month": ([PICKUP], f"NOT in_month({PICKUP})"),
    "speed_over_100": (["trip_distance", *TIMES],
                       f"{SECONDS} > 0 AND trip_distance * 3600 > 100 * {SECONDS}"),
    "zero_passengers": (["passenger_count"], "passenger_count = 0"),
    "bad_pickup_zone": (["pulocationid"], f"pulocationid NOT IN {ZONES}"),
    "bad_dropoff_zone": (["dolocationid"], f"dolocationid NOT IN {ZONES}"),
    # The tiny extra 1e-6 stops rounding noise from counting a gap of exactly 0.01
    "total_mismatch": (["total_amount"],
                       "abs(total_amount - ({parts})) > 0.01 + 1e-6"),
    "night_share": ([PICKUP], f"hour({PICKUP}) < 6"),
}
# metric suffix: (columns it needs, value) for the median and 95th percentile
LEVELS = {name: ([name], name)
          for name in ("trip_distance", "fare_amount", "tip_amount", "total_amount")}
LEVELS["duration_min"] = (TIMES, f"{SECONDS} / 60")


def _usable_columns(families: dict[str, str]) -> set[str]:
    """Columns that are present with the right type family. Others give empty metrics."""
    expected = dict.fromkeys(NUMERIC, "number") | dict.fromkeys(TIMES, "timestamp")
    return {c for c, family in expected.items() if families.get(c) in (family, "unknown")}


def _create_trips_view(source: Path | str, usable: set[str], month: str,
                       con: duckdb.DuckDBPyConnection) -> int:
    """Create the helpers the queries use. Returns the number of days in the month."""
    year, number = map(int, month.split("-"))
    days = monthrange(year, number)[1]
    first = f"DATE '{month}-01'"
    con.execute(f"CREATE OR REPLACE TEMP MACRO in_month(t) AS "
                f"t >= {first} AND t < {first} + INTERVAL 1 MONTH")
    zones = ROOT / load_config()["paths"]["zones"]
    con.execute(f"CREATE TEMP TABLE IF NOT EXISTS zones AS SELECT LocationID FROM read_csv('{zones}')")
    selected = [f"CAST({c} AS DOUBLE) AS {c}" if c in NUMERIC else f"CAST({c} AS TIMESTAMP) AS {c}"
                for c in sorted(usable)]
    con.execute(f"CREATE OR REPLACE TEMP VIEW trips AS "
                f"SELECT {', '.join(selected) or '1 AS none'} FROM {relation(source)}")
    return days


def _main_metrics(usable: set[str], days: int, con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Row counts, shares of nulls and broken rules, medians and 95th percentiles."""
    parts = " + ".join(f"coalesce({c}, 0)" for c in FEES if c in usable) or "0"
    queries = {"rows": "count(*)", "rows_per_day": f"count(*) / {days}"}
    if PICKUP in usable:
        queries["days_missing"] = (
            f"{days} - count(DISTINCT CAST({PICKUP} AS DATE)) FILTER (in_month({PICKUP}))")
    for column in NULL_CHECKED:
        if column in usable:
            queries[f"null_{column}"] = f"count_if({column} IS NULL) / count(*)"
    for metric, (needed, condition) in RULES.items():
        if usable.issuperset(needed):
            queries[metric] = f"count_if({condition.format(parts=parts)}) / count(*)"
    for name, (needed, value) in LEVELS.items():
        if usable.issuperset(needed):
            queries[f"p50_{name}"] = f"quantile_cont({value}, 0.5)"
            queries[f"p95_{name}"] = f"quantile_cont({value}, 0.95)"
    values = con.execute(f"SELECT {', '.join(queries.values())} FROM trips").fetchone()
    return dict(zip(queries, values))


def _column_statistics(column: str, rows: int, con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Min, max, mean, std, distinct count and top-value share, plus code shares.

    Works from sorted value counts. Adding in a fixed order gives exactly the same result every
    time; adding millions of decimals in parallel does not.
    """
    counted = con.execute(f"SELECT {column} AS v, count(*) AS n FROM trips "
                          f"WHERE {column} IS NOT NULL GROUP BY v ORDER BY v").fetchnumpy()
    values, counts = np.asarray(counted["v"], float), np.asarray(counted["n"], float)
    result = {f"distinct_{column}": float(len(values))}
    if len(values):
        total = counts.sum()
        mean = (values * counts).sum() / total
        result |= {
            f"min_{column}": values[0],
            f"max_{column}": values[-1],
            f"mean_{column}": mean,
            f"std_{column}": np.sqrt((counts * (values - mean) ** 2).sum() / total),
            f"top_share_{column}": counts.max() / total,
        }
    if column in CODES:
        result |= {f"share_{column}_{v:g}": n / rows for v, n in zip(values, counts)}
    return result


def build_profile(source: Path | str, month: str, con: duckdb.DuckDBPyConnection | None = None,
                  allow_holdout: bool = False) -> dict[str, float]:
    """Profile one month. `source` is a Parquet file (Path) or a DuckDB table name (str).

    Pass `con` when the source is a temp table, because it is visible only in its own connection.
    Metrics of absent columns are left out here and become NaN in `profiles_table`.
    """
    _check_lock(month, allow_holdout)
    con = con or duckdb.connect()
    usable = _usable_columns(column_families(source, con))
    days = _create_trips_view(source, usable, month, con)
    profile = _main_metrics(usable, days, con)
    if not profile["rows"]:
        raise ValueError(f"{month} has no rows")
    # Extra copies only: a row that appears twice counts once as a duplicate. All columns are compared.
    distinct = con.execute(
        f"SELECT count(*) FROM (SELECT DISTINCT * FROM {relation(source)})").fetchone()[0]
    profile["duplicate_share"] = 1 - distinct / profile["rows"]
    for column in NUMERIC:
        if column in usable:
            profile |= _column_statistics(column, profile["rows"], con)
    return {name: float(value) for name, value in profile.items() if value is not None}


def profiles_table(profiles: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One row per month. A code that did not occur is 0; metrics of absent columns are NaN."""
    table = pd.DataFrame.from_dict(profiles, orient="index").sort_index()
    table.index.name = "month"
    return fill_absent_codes(table)


def fill_absent_codes(table: pd.DataFrame) -> pd.DataFrame:
    """Set the share of a code to 0 in months where the column exists but the code did not occur."""
    table = table.copy()
    for column in CODES:
        shares = [c for c in table if c.startswith(f"share_{column}_")]
        if shares:
            present = table[f"distinct_{column}"].notna()
            table.loc[present, shares] = table.loc[present, shares].fillna(0.0)
    return table


def load_profiles(months: list[str], allow_holdout: bool = False) -> pd.DataFrame:
    """Profiles of these months. Each is computed once, then read from results/profiles/."""
    folder = ROOT / load_config()["paths"]["profiles"]
    profiles = {}
    for month in months:
        path = month_path(month, allow_holdout)
        cached = folder / f"{month}.json"
        if not cached.exists():
            temporary = cached.with_suffix(".part")
            profile = build_profile(path, month, allow_holdout=allow_holdout)
            temporary.write_text(json.dumps(profile, indent=1) + "\n")
            temporary.replace(cached)
        profiles[month] = json.loads(cached.read_text())
    return profiles_table(profiles)


if __name__ == "__main__":
    periods = [load_config()["months"][name] for name in ("history", "tuning", "test")]
    table = load_profiles([m for p in periods for m in list_months(p["start"], p["end"])])
    table.to_parquet(ROOT / load_config()["paths"]["profiles"] / "profiles.parquet")
    print(f"{table.shape[0]} profiles, {table.shape[1]} numbers each")
