"""Step 2: check that a month has the columns we expect, with the expected type families."""

from calendar import monthrange
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import duckdb
import yaml

from steps.s1_load import ROOT, list_months, month_path

NUMBER_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "FLOAT", "DOUBLE", "DECIMAL",
                "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT")
PUBLISH_DELAY = timedelta(days=60)  # a month's file appears roughly 60 days after the month ends


def load_registry(path: Path = ROOT / "registry.yaml") -> list[dict]:
    """Read the known changes."""
    return yaml.safe_load(path.read_text())


def known_in_time(entry: dict, month: str) -> bool:
    """True if the change was already public when the file of this month was published."""
    year, number = map(int, month.split("-"))
    month_end = date(year, number, monthrange(year, number)[1])
    return entry["known_from"] <= month_end + PUBLISH_DELAY


def relation(source: Path | str) -> str:
    """SQL text that reads a source: a Path is a Parquet file, a string is a table name."""
    return f"read_parquet('{source}')" if isinstance(source, Path) else source


def type_family(sql_type: str) -> str:
    """Group exact types, because TLC stores the same column as integer or double."""
    if sql_type.startswith(NUMBER_TYPES):
        return "number"
    if sql_type.startswith("TIMESTAMP"):
        return "timestamp"
    return "text" if sql_type == "VARCHAR" else sql_type.lower()


def column_families(source: Path | str, con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    """Lower-cased column name -> type family. A completely empty column is 'unknown'."""
    described = con.execute(f"DESCRIBE SELECT * FROM {relation(source)}").fetchall()
    counts = ", ".join(f'count("{row[0]}")' for row in described)
    filled = con.execute(f"SELECT {counts} FROM {relation(source)}").fetchone()
    return {
        row[0].lower(): type_family(row[1]) if count else "unknown"
        for row, count in zip(described, filled)
    }


@lru_cache
def reference_schema() -> dict[str, str]:
    """The columns of 2023 and their type families."""
    reference: dict[str, str] = {}
    with duckdb.connect() as con:
        for month in list_months("2023-01", "2023-12"):
            for name, family in column_families(month_path(month), con).items():
                if reference.setdefault(name, family) != family:
                    raise ValueError(f"2023 files disagree on the type of {name}")
    return reference


def check_schema(columns: dict[str, str], month: str, registry: list[dict],
                 reference: dict[str, str] | None = None) -> dict:
    """Compare column families with the 2023 reference.

    A missing column, a changed family, or an extra column that no registry entry covers
    makes schema_ok False. Empty columns are only noted.
    """
    reference = reference_schema() if reference is None else reference
    # A registered column stays valid after end_month: from then on it is part of the schema
    registered = {
        column
        for entry in registry
        if entry["start_month"] <= month and known_in_time(entry, month)
        for column in entry.get("columns", [])
    }
    missing = sorted(set(reference) - set(columns))
    extra = sorted(set(columns) - set(reference) - registered)
    changed = {
        name: f"{reference[name]} -> {family}"
        for name, family in columns.items()
        if name in reference and family not in ("unknown", reference[name])
    }
    return {
        "missing": missing,
        "extra": extra,
        "changed": changed,
        "empty": sorted(name for name, family in columns.items() if family == "unknown"),
        "registered": sorted(registered & set(columns)),
        "schema_ok": not (missing or extra or changed),
    }
