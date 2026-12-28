"""Schema check on made-up column lists."""

from datetime import date

import duckdb

from steps.s2_schema import check_schema, column_families, known_in_time

REFERENCE = {"fare": "number", "flag": "text", "pickup": "timestamp"}
REGISTRY = [{"start_month": "2025-01", "end_month": "2025-03", "known_from": date(2025, 1, 5),
             "columns": ["new_fee"]}]


def check(columns, month="2025-01"):
    return check_schema(columns, month, REGISTRY, REFERENCE)


def test_same_columns_pass():
    assert check(REFERENCE)["schema_ok"]


def test_missing_column_fails():
    result = check({"fare": "number", "flag": "text"})
    assert result["missing"] == ["pickup"] and not result["schema_ok"]


def test_changed_family_fails():
    result = check(REFERENCE | {"fare": "text"})
    assert result["changed"] == {"fare": "number -> text"} and not result["schema_ok"]


def test_extra_column_needs_the_registry():
    assert check(REFERENCE | {"distance": "number"})["extra"] == ["distance"]
    assert check(REFERENCE | {"new_fee": "number"})["schema_ok"]
    assert check(REFERENCE | {"new_fee": "number"}, "2025-12")["schema_ok"]  # valid after end_month
    assert not check(REFERENCE | {"new_fee": "number"}, "2024-12")["schema_ok"]  # before it started


def test_empty_column_is_noted_but_is_not_an_error():
    result = check(REFERENCE | {"flag": "unknown"})
    assert result["empty"] == ["flag"] and result["schema_ok"]


def test_registry_cannot_use_later_knowledge():
    entry = {"known_from": date(2025, 3, 18)}
    assert not known_in_time(entry, "2024-12")
    assert known_in_time(entry, "2025-01")


def test_families_ignore_case_and_number_type():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT 1::INTEGER AS A, 1.5::DOUBLE AS b, 'x' AS c, "
                "TIMESTAMP '2024-01-01' AS d, NULL::INTEGER AS e")
    assert column_families("t", con) == {
        "a": "number", "b": "number", "c": "text", "d": "timestamp", "e": "unknown"}
