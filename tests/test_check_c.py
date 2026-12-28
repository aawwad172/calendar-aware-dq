"""Check C: the experiment itself. Uses the downloaded files and the cached damaged profiles."""

import copy
import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from experiments.corrupt import (copy_path, damaged_profile, days_to_drop, experiment_scope,
                                 load_original, scenarios)
from experiments.evaluate import GENUINE, average_precision, paired_f1, score_method_month, score_settings
from steps.s1_load import ROOT, is_current, list_months, load_config, month_path, read_manifest
from steps.s3_profile import load_profiles

CONFIG = load_config()
MONTHS = list_months("2024-01", "2025-12")
pytestmark = pytest.mark.skipif(not month_path("2024-01").exists(), reason="data not downloaded")


def cached(month: str, name: str) -> dict:
    return json.loads(copy_path(month, name, CONFIG).read_text())


def fake_scores(genuine: float, damaged: float) -> pd.DataFrame:
    """A method that gives every genuine month one score and every damaged copy another."""
    months, names = experiment_scope("tuning", CONFIG)
    return pd.DataFrame([{"month": m, "scenario": n, "score": genuine if n == GENUINE else damaged}
                         for m in months for n in [GENUINE, *names]])


def test_all_840_damaged_profiles_are_cached():
    assert len([1 for m in MONTHS for n in scenarios(CONFIG) if copy_path(m, n, CONFIG).exists()]) == 840


@pytest.mark.parametrize("name", ["null_fare_10", "km_50", "duplicate_10", "drop_days_10",
                                  "swap_50", "rename_column"])
def test_same_damage_twice_gives_identical_profiles(name):
    with duckdb.connect() as con:
        load_original(month_path("2024-02"), con)
        again = damaged_profile(*scenarios(CONFIG)[name], "2024-02", CONFIG["seed"], con)
    assert again == cached("2024-02", name)


def test_share_of_rows_selected_at_10_percent():
    shares = [cached(m, n)["selected_share"] for m in MONTHS for n in scenarios(CONFIG)
              if n.endswith("_10") and n != "drop_days_10"]
    assert len(shares) == 24 * 10
    assert 0.098 <= min(shares) and max(shares) <= 0.102


def test_drop_days_removes_the_right_number_of_days():
    genuine = load_profiles(MONTHS)["days_missing"]
    for month in MONTHS:
        for name, (error, share) in scenarios(CONFIG).items():
            if error == "drop_days":
                removed = cached(month, name)["profile"]["days_missing"] - genuine[month]
                assert removed == days_to_drop(share, month)


def test_flag_everything_scores_two_thirds():
    assert paired_f1(fake_scores(1, 1), 0.5) == pytest.approx(2 / 3)


def test_never_flag_scores_zero():
    assert paired_f1(fake_scores(0, 0), 0.5) == 0


def test_perfect_method_scores_one():
    perfect = fake_scores(0, np.inf)
    assert paired_f1(perfect, 0.5) == 1 and average_precision(perfect) == 1


def test_raw_files_are_unchanged():
    manifest = read_manifest(ROOT / CONFIG["paths"]["manifest"])
    assert len(manifest) == 49
    assert all(is_current(ROOT / name, entry) for name, entry in manifest.items())


@pytest.mark.parametrize("method", CONFIG["experiments"]["methods"])
def test_months_after_last_scored_month_cannot_be_scored(method):
    locked = copy.deepcopy(CONFIG)
    locked["months"]["last_scored_month"] = "2024-12"
    for config, month in ((locked, "2025-01"), (CONFIG, "2026-01")):
        with pytest.raises(PermissionError):
            score_method_month(method, month, ["km_10"], score_settings(method, config), config)
