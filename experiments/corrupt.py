"""Damage a copy of a month inside DuckDB and keep only the profile of the damaged copy."""

import json
import sys
from calendar import monthrange
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import duckdb

from steps.s1_load import ROOT, list_months, load_config, month_path
from steps.s2_schema import column_families
from steps.s3_profile import build_profile

BUCKETS = 10_000

# name: {column: new value in the selected rows}
VALUE_CHANGES = {
    "null_fare": {"fare_amount": "NULL"},
    "km": {"trip_distance": "trip_distance * 1.609344"},
    "cents": {"fare_amount": "fare_amount * 100"},
    "negative": {"fare_amount": "-abs(fare_amount)"},
    "bad_zone": {"pulocationid": "999"},
    "remap_code": {"payment_type": "CASE WHEN payment_type = 1 THEN 2 ELSE payment_type END"},
    "swap": {"trip_distance": "fare_amount", "fare_amount": "trip_distance"},
    "shift_hour": {c: f"{c} + INTERVAL 1 HOUR"
                   for c in ("tpep_pickup_datetime", "tpep_dropoff_datetime")},
    "shift_month": {c: f"{c} + INTERVAL 1 MONTH"
                    for c in ("tpep_pickup_datetime", "tpep_dropoff_datetime")},
}
# Extra test, not one of the 35 scenarios: like km, but rounded to 2 decimals as in the real files
EXTRA_CHANGES = {"km_rounded": {"trip_distance": "round(trip_distance * 1.609344, 2)"}}
WITH_INTENSITY = [*VALUE_CHANGES, "duplicate", "drop_days"]
SCHEMA_CHANGES = {"drop_column": "* EXCLUDE (trip_distance)",
                  "rename_column": "* RENAME (trip_distance AS distance)"}


def scenarios(config: dict) -> dict[str, tuple[str, float | None]]:
    """Scenario name, such as km_10, -> (error type, share of rows)."""
    listed = {f"{error}_{round(share * 100):02d}": (error, share)
              for error in WITH_INTENSITY for share in config["experiments"]["intensities"]}
    return listed | {error: (error, None) for error in SCHEMA_CHANGES}


def extra_scenarios(config: dict) -> dict[str, tuple[str, float | None]]:
    """Scenarios of the extra tests, named and described in the same way."""
    return {f"{error}_{round(share * 100):02d}": (error, share)
            for error in EXTRA_CHANGES for share in config["experiments"]["intensities"]}


def days_to_drop(share: float, month: str) -> int:
    """How many days drop_days removes from the end of the month: at least 1."""
    return max(1, round(share * monthrange(*map(int, month.split("-")))[1]))


def selected_rows(share: float, seed: int) -> str:
    """SQL condition that picks the same rows every time."""
    return f"hash(file_row_number, {seed}) % {BUCKETS} < {round(share * BUCKETS)}"


def load_original(path: Path, con: duckdb.DuckDBPyConnection) -> None:
    """Copy a month into the temp table `original`, with row numbers. The file is only read."""
    con.execute(f"CREATE OR REPLACE TEMP TABLE original AS "
                f"SELECT * FROM read_parquet('{path}', file_row_number = true)")


def corrupt(error: str, share: float | None, month: str, seed: int,
            con: duckdb.DuckDBPyConnection) -> float | None:
    """Create the temp table `damaged` from `original`. Returns the share of rows selected."""
    clean = "SELECT * EXCLUDE (file_row_number) FROM original"
    if error in SCHEMA_CHANGES:
        query, chosen = f"SELECT {SCHEMA_CHANGES[error]} FROM ({clean})", None
    elif error == "drop_days":
        end = f"(DATE '{month}-01' + INTERVAL 1 MONTH)"
        chosen = (f"(tpep_pickup_datetime >= {end} - INTERVAL {days_to_drop(share, month)} DAY "
                  f"AND tpep_pickup_datetime < {end})")
        query = f"{clean} WHERE {chosen} IS NOT TRUE"
    elif error == "duplicate":
        chosen = selected_rows(share, seed)
        query = f"{clean} UNION ALL {clean} WHERE {chosen}"
    else:
        chosen = selected_rows(share, seed)
        replaced = ", ".join(f"CASE WHEN {chosen} THEN {value} ELSE {column} END AS {column}"
                             for column, value in (VALUE_CHANGES | EXTRA_CHANGES)[error].items())
        query = f"SELECT * EXCLUDE (file_row_number) REPLACE ({replaced}) FROM original"
    con.execute(f"CREATE OR REPLACE TEMP TABLE damaged AS {query}")
    if chosen is None:
        return None
    return con.execute(f"SELECT count_if({chosen}) / count(*) FROM original").fetchone()[0]


def damaged_profile(error: str, share: float | None, month: str, seed: int,
                    con: duckdb.DuckDBPyConnection) -> dict:
    """Damage the loaded month and return its columns, profile and share of rows selected."""
    selected = corrupt(error, share, month, seed, con)
    return {"selected_share": selected, "columns": column_families("damaged", con),
            "profile": build_profile("damaged", month, con)}


def copy_path(month: str, scenario: str, config: dict) -> Path:
    """Where the profile of one damaged copy is cached."""
    return ROOT / config["paths"]["corrupted"] / month / f"{scenario}.json"


def build_month(month: str, names: list[str], config: dict) -> int:
    """Build the damaged profiles of one month that are not cached yet. Returns how many."""
    listed = scenarios(config) | extra_scenarios(config)
    todo = [n for n in names if not copy_path(month, n, config).exists()]
    if not todo:
        return 0
    with duckdb.connect(config={"threads": config["experiments"]["threads_per_worker"]}) as con:
        load_original(month_path(month), con)
        for name in todo:
            content = damaged_profile(*listed[name], month, config["seed"], con)
            path = copy_path(month, name, config)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            temporary.write_text(json.dumps(content) + "\n")
            temporary.replace(path)
    return len(todo)


def load_copies(month: str, names: list[str], config: dict) -> dict[str, dict]:
    """Cached damaged copies of one month."""
    return {name: json.loads(copy_path(month, name, config).read_text()) for name in names}


def experiment_scope(period: str, config: dict, quick: bool = False) -> tuple[list[str], list[str]]:
    """Months and scenario names of an experiment. Quick mode uses a few of each."""
    months = list_months(config["months"][period]["start"], config["months"][period]["end"])
    if quick:
        settings = config["experiments"]["quick"]
        return months[:settings["months"]], settings["scenarios"]
    return months, list(scenarios(config))


def build_all(config: dict, quick: bool = False) -> None:
    """Build every damaged profile of 2024 and 2025, several months at a time."""
    extra = [] if quick else list(extra_scenarios(config))
    jobs = [(m, *experiment_scope(p, config, quick)[1:])
            for p in (("tuning",) if quick else ("tuning", "test"))
            for m in experiment_scope(p, config, quick)[0]]
    with ProcessPoolExecutor(config["experiments"]["workers"]) as pool:
        futures = {pool.submit(build_month, m, names + extra, config): m for m, names in jobs}
        for future in as_completed(futures):
            print(f"{futures[future]}: {future.result()} built", flush=True)


if __name__ == "__main__":
    build_all(load_config(), quick="--quick" in sys.argv)
