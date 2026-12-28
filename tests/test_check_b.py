"""Check B: the scoring logic on tiny made-up series."""

import copy
from datetime import date

import numpy as np
import pandas as pd
import pytest

from steps.pipeline import run_pipeline, score_in_order
from steps.s1_load import list_months, load_config
from steps.s4_score import mad, rolling_center, score_metric, score_month
from steps.s5_decide import decide, release

SCHEMA_OK = {"schema_ok": True, "missing": [], "extra": [], "changed": {}, "empty": []}


def settings(**changes) -> dict:
    config = copy.deepcopy(load_config())
    config["detector"] |= changes
    return config


def series(first: str, last: str, value: float = 100.0, **changes) -> pd.DataFrame:
    """Trips per day with a small fixed wobble. `changes` maps 'm2024_03' to a value."""
    months = list_months(first, last)
    values = [value * (1 + 0.005 * (-1) ** i) for i in range(len(months))]
    table = pd.DataFrame({"rows_per_day": values}, index=months)
    for name, changed in changes.items():
        table.loc[name[1:].replace("_", "-"), "rows_per_day"] = changed
    return table


def run(table: pd.DataFrame, first: str, config: dict, registry=()) -> dict[str, dict]:
    months = [m for m in table.index if m >= first]
    results = score_in_order(months, table, dict.fromkeys(months, SCHEMA_OK), list(registry), config)
    return {r["month"]: r for r in results}


def test_1_center_and_mad_by_hand():
    past = pd.Series([4, 5, 4.5], index=["2024-01", "2024-02", "2024-03"])
    assert rolling_center(past, 3) == 4.5
    assert mad(past.to_numpy()) == 0.5


def test_1b_spread_uses_the_factor_and_no_floor():
    detector = settings(k_spread=3, floor_scale=0)["detector"]
    past = pd.Series([4.5, 4, 5, 4.5], index=list_months("2024-01", "2024-04"))
    result = score_metric(6.0, "2024-05", past, "ratio", detector)
    assert result["z_r"] == pytest.approx(1.5 / (1.4826 * 0.5))


def test_2_unusual_december_that_matches_last_december():
    table = series("2022-01", "2023-12", m2022_12=130.0, m2023_12=130.0)
    result = score_month(table.loc["2023-12"], "2023-12", table.loc[:"2023-11"], [], settings())
    row = result["metrics"].loc["rows_per_day"]
    assert row["z_r"] > 5
    assert row["c"] < 1


def test_3_far_from_both_references_is_quarantined():
    table = series("2022-01", "2024-01", m2024_01=200.0)
    assert run(table, "2024-01", settings())["2024-01"]["decision"] == "QUARANTINE"


def test_4_registered_metric_gives_warn_not_quarantine():
    table = series("2022-01", "2024-01", m2024_01=200.0)
    entry = {"id": "x", "start_month": "2024-01", "end_month": "2024-01",
             "known_from": date(2024, 1, 1), "metrics": ["rows_per_day"]}
    result = run(table, "2024-01", settings(), [entry])["2024-01"]
    assert result["metrics"].loc["rows_per_day", "c"] > 5
    assert result["decision"] == "WARN"


@pytest.mark.parametrize("policy", ["reviewed", "auto_warn", "never"])
def test_5_no_look_ahead(policy):
    table = series("2022-01", "2024-12", m2024_03=108.0)
    changed = table.copy()
    changed.loc["2024-07":, "rows_per_day"] = [1, 900, 3, 500, 7, 2]
    changed["distinct_vendorid"] = 1.0
    changed["share_vendorid_9"] = 0.0  # a code that first appears after June
    changed.loc["2024-07":, "share_vendorid_9"] = 0.5
    config = settings(history_policy=policy)
    before, after = run(table, "2024-01", config), run(changed, "2024-01", config)
    for month in list_months("2024-01", "2024-06"):
        assert before[month]["decision"] == after[month]["decision"]
        assert before[month]["score"] == after[month]["score"]
        pd.testing.assert_frame_equal(before[month]["metrics"], after[month]["metrics"])


def test_5b_history_with_the_month_itself_or_later_is_refused():
    table = series("2022-01", "2024-06")
    with pytest.raises(ValueError):
        score_month(table.loc["2024-05"], "2024-05", table, [], settings())


def test_6_reviewed_policy_recovers_after_a_permanent_step_up():
    table = series("2022-01", "2024-12")
    table.loc["2024-03":, "rows_per_day"] *= 1.3
    decisions = {m: r["decision"] for m, r in run(table, "2024-01", settings()).items()}
    assert decisions["2024-03"] == "QUARANTINE"
    assert all(decisions[m] == "ACCEPT" for m in list_months("2024-06", "2024-12"))


def test_7_months_after_last_scored_month_are_refused():
    config = settings()
    assert config["months"]["last_scored_month"] < "2026-01"  # 2026 is never scored without permission
    config["months"]["last_scored_month"] = "2024-12"
    table = series("2022-01", "2025-01")
    with pytest.raises(PermissionError):
        score_month(table.loc["2025-01"], "2025-01", table.loc[:"2024-12"], [], config)
    with pytest.raises(PermissionError):
        run(table, "2024-01", config)
    with pytest.raises(PermissionError):
        run_pipeline(["2024-12", "2025-01"], config)


def test_fewer_than_four_past_values_is_not_scored():
    detector = settings()["detector"]
    past = pd.Series([1.0, 1.0, 1.0], index=list_months("2024-01", "2024-03"))
    assert score_metric(9.0, "2024-04", past, "ratio", detector)["status"] == "not_enough_history"
    assert score_metric(np.nan, "2024-04", past, "ratio", detector)["status"] == "no_value"


def test_no_last_year_uses_the_rolling_score_alone():
    table = series("2024-01", "2024-06", m2024_06=200.0)
    result = score_month(table.loc["2024-06"], "2024-06", table.loc[:"2024-05"], [], settings())
    row = result["metrics"].loc["rows_per_day"]
    assert row["seasonal"] == "seasonal_unavailable" and row["c"] == row["z_r"]


def test_new_code_is_compared_with_zero():
    table = series("2022-01", "2023-12").assign(distinct_vendorid=2.0, share_vendorid_1=1.0)
    new = pd.Series({"rows_per_day": 100.0, "distinct_vendorid": 2.0, "share_vendorid_8": 1.0})
    result = score_month(new, "2024-01", table, [], settings())
    assert result["metrics"].loc["share_vendorid_8", "expected_rolling"] == 0
    assert result["metrics"].loc["share_vendorid_8", "c"] > 5


def test_schema_problem_is_quarantined_and_policies_differ():
    detector = settings()["detector"]
    calm = pd.DataFrame({"c": [0.1]})
    assert decide(False, 0.1, calm, detector) == "QUARANTINE"
    assert release("QUARANTINE", "reviewed") == (True, True)
    assert release("QUARANTINE", "reviewed", genuine=False) == (False, True)
    assert release("WARN", "auto_warn") == (True, False)
    assert release("WARN", "never") == (False, False)
