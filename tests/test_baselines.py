"""Each baseline on tiny made-up data where the answer can be worked out, and the settings rule."""

import copy

import numpy as np
import pandas as pd
import pytest

from experiments import baseline_knn
from experiments.baseline_avh import chebyshev_limit, score_avh
from experiments.baseline_prophet import forecast, forecast_month
from experiments.baseline_rules import score_rules
from experiments.evaluate import GENUINE, cut_off, tune
from steps.s1_load import list_months, load_config
from steps.s3_profile import CODES, NUMERIC

CONFIG = load_config()
YEARS = list_months("2022-01", "2023-12")


def rules_profile(**changes) -> pd.Series:
    return pd.Series({"rows_per_day": 100.0, "days_missing": 0.0, "negative_fare": 0.01,
                      "null_fare_amount": 0.0, "share_vendorid_1": 1.0} | changes)


REFERENCE = pd.DataFrame({m: rules_profile(negative_fare=0.01 if i else 0.02)
                          for i, m in enumerate(YEARS)}).T


@pytest.mark.parametrize("changes, score, rule", [
    ({"negative_fare": 0.06}, 0.06 / 0.03, "negative_fare"),         # limit 1.5 x 0.02
    ({"null_fare_amount": 0.002}, 2.0, "null_fare_amount"),          # limit is the minimum, 0.001
    ({"rows_per_day": 240.0}, 2.0, "rows_per_day"),                  # limit 1.2 x 100
    ({"rows_per_day": 40.0}, 2.0, "rows_per_day"),                   # limit 0.8 x 100
    ({"share_vendorid_9": 0.005}, 5.0, "new_codes_vendorid"),
    ({"days_missing": 1.0}, (1 / 31) / 0.001, "days_missing_share"),
])
def test_rules_by_hand(changes, score, rule):
    assert score_rules(rules_profile(**changes), "2024-01", REFERENCE, 1.5) == (pytest.approx(score), rule)


def test_rules_accept_a_normal_month():
    assert score_rules(rules_profile(), "2024-01", REFERENCE, 1.5)[0] < 1


def test_knn_nearest_by_hand():
    squares = np.array([[9.0, 16.0], [0, 1], [0, 4], [0, 9], [0, 16], [0, 36]])  # distances 5 1 2 3 4 6
    assert baseline_knn.nearest(squares)[0] == 3


def test_knn_separates_a_normal_month_from_a_damaged_one():
    rng = np.random.default_rng(0)
    names = [f"{s}_{c}" for c in NUMERIC for s in baseline_knn.STATISTICS]
    table = pd.DataFrame(10 + rng.normal(size=(25, len(names))), index=list_months("2022-01", "2024-01"),
                         columns=names)
    for column in CODES:
        table[f"share_{column}_1"] = 1.0
    past = table.iloc[:-1]
    normal = past.mean()
    assert baseline_knn.score_knn(normal, past, {})[0] < 1
    damaged = normal.where(normal.index != "mean_fare_amount", 1000.0)
    score, cause = baseline_knn.score_knn(damaged, past, {})
    assert score > 1 and cause == "mean_fare_amount"


def test_yearly_changes_by_hand():
    months = list_months("2022-01", "2023-12")
    history = pd.DataFrame({"rows_per_day": 100.0, "negative_fare": 0.01}, index=months)
    history.loc["2023-01", ["rows_per_day", "negative_fare"]] = [200.0, 0.03]
    now, past = baseline_knn.yearly_changes(
        pd.Series({"rows_per_day": 300.0, "negative_fare": 0.05}), "2024-01", history)
    assert list(past.index) == list_months("2023-01", "2023-12")  # 2022 has no year-ago month
    assert past.loc["2023-01"].tolist() == pytest.approx([np.log(2), 0.02])
    assert past.loc["2023-02"].tolist() == [0, 0]
    assert now.loc["now"].tolist() == pytest.approx([np.log(1.5), 0.02])


def test_yoy_knn_ignores_a_yearly_pattern_but_flags_a_break():
    rng = np.random.default_rng(0)
    months = list_months("2022-01", "2023-12")
    season = [0.10 if m.endswith("-01") else 0.02 for m in months]
    history = pd.DataFrame({"night_share": season + rng.normal(0, 0.001, 24)}, index=months)
    assert baseline_knn.score_knn_yoy(pd.Series({"night_share": 0.10}), "2024-01", history, {})[0] < 1
    assert baseline_knn.score_knn_yoy(pd.Series({"night_share": 0.02}), "2024-01", history, {})[0] > 1


def test_avh_by_hand():
    history = pd.DataFrame({"negative_fare": [0.01, 0.02, 0.03, 0.02]}, index=list_months("2023-09", "2023-12"))
    score, metric = score_avh(pd.Series({"negative_fare": 0.05}), "2024-01", history, CONFIG["detector"])
    assert metric == "negative_fare"
    assert score == pytest.approx(0.03 / (np.std([1, 2, 3, 2], ddof=1) / 100 + 0.001))


def test_avh_published_limit_is_ten():
    assert chebyshev_limit(0.01) == pytest.approx(10)
    assert CONFIG["experiments"]["methods"]["B2_avh_simplified"]["start"]["limit"] == 10


def test_prophet_is_repeatable_and_follows_the_season():
    values = [10 + 3 * (m.endswith("-12")) for m in YEARS]
    past = pd.Series(values, index=YEARS, dtype=float)
    december = forecast(past, "2024-12", "level", 42)
    assert december == forecast(past, "2024-12", "level", 42)
    assert december["forecast"] > forecast(past, "2024-06", "level", 42)["forecast"] + 1


def test_prophet_cannot_forecast_2026():
    with pytest.raises(PermissionError):
        forecast_month("2026-01", CONFIG)


def test_baselines_need_more_than_the_limit_and_ours_needs_the_limit():
    assert cut_off("ours", {"tau_q": 4}, CONFIG) == 4
    assert cut_off("B1_knn", {"threshold": 1}, CONFIG) > 1
    assert cut_off("B0_rules", {"tolerance": 3}, CONFIG) == cut_off("B1_knn", {"threshold": 1}, CONFIG)


def test_rule_prefers_fewer_reviews_within_the_margin():
    # Damaged copies score 2.7; two genuine months score 1.4, which flags them only at low limits
    config = copy.deepcopy(CONFIG)
    config["experiments"]["methods"]["B1_knn"]["grid"] = {"threshold": [1, 1.5, 2, 3]}
    rows = [{"month": m, "scenario": s, "score": 2.7 if s == "km_10" else 1.4 if m < "2024-03" else 0.5}
            for m in list_months("2024-01", "2024-12") for s in (GENUINE, "km_10")]
    table = tune("B1_knn", pd.DataFrame(rows), config)
    chosen = table[table["chosen"]].iloc[0]
    assert chosen["threshold"] == 2 and chosen["reviews"] == 0  # 1.5 and 2 are equal: the higher wins
