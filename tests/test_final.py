"""The final test: frozen settings, resampling, and agreement with the 2024 tables."""

import re
import subprocess

import numpy as np
import pandas as pd
import pytest

from experiments.ablation import judge
from experiments.evaluate import GENUINE, paired_f1
from experiments.final_test import load_frozen, resampled_f1, runs
from experiments.readme_tables import filled
from steps.pipeline import with_frozen_settings
from steps.s1_load import ROOT, list_months, load_config

CONFIG = load_config()
FROZEN_COMMIT = "b3c62bd"


def test_frozen_settings_are_those_of_the_commit():
    path = "results/tables/frozen_settings.yaml"
    committed = subprocess.run(["git", "show", f"{FROZEN_COMMIT}:{path}"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout
    assert (ROOT / path).read_text() == committed


def test_main_table_uses_the_frozen_settings():
    frozen, listed = load_frozen(CONFIG), runs(load_frozen(CONFIG))
    assert len(listed) == 15
    assert listed["ours | chosen"]["setting"] == {"k_spread": 6, "floor_scale": 1.0, "tau_q": 4.0, "tau_w": 2.0}
    assert listed["B1_yoy | chosen"]["setting"] == frozen["B1_yoy"]["chosen"]
    assert with_frozen_settings(CONFIG)["detector"]["tau_q"] == 4


def test_resampling_keeps_a_month_and_its_copies_together():
    months = list_months("2025-01", "2025-03")
    rng = np.random.default_rng(0)
    scores = pd.DataFrame([{"month": m, "scenario": s, "score": rng.random()}
                           for m in months for s in (GENUINE, "a", "b", "c")])
    once = resampled_f1(scores, 0.4, months, np.ones((1, 3)))[0]
    assert once == pytest.approx(paired_f1(scores, 0.4))
    # Drawing January twice and March once is the same as a table with those rows
    copies = pd.concat([scores[scores["month"] == m] for m in ("2025-01", "2025-01", "2025-03")])
    assert resampled_f1(scores, 0.4, months, np.array([[2.0, 0, 1]]))[0] == pytest.approx(paired_f1(copies, 0.4))


def test_ablation_variants_by_hand():
    metrics = pd.DataFrame({"z_r": [6.0, 1.0], "z_s": [1.0, 3.0], "c": [1.0, 1.0], "registry": [None, None]})
    result, setting = {"metrics": metrics, "schema_ok": True}, {"tau_q": 4, "tau_w": 2}
    assert judge(result, {}, setting) == {"score": 1.0, "decision": "ACCEPT"}
    assert judge(result, {"compare": "z_r"}, setting) == {"score": 6.0, "decision": "QUARANTINE"}
    assert judge(result, {"compare": "z_s"}, setting) == {"score": 3.0, "decision": "WARN"}
    assert judge(result, {"warn_on": "either"}, setting) == {"score": 1.0, "decision": "WARN"}
    assert judge(result | {"schema_ok": False}, {}, setting)["score"] == np.inf


def test_readme_numbers_come_from_the_tables():
    text = (ROOT / "README.md").read_text()
    assert filled(text) == text
    outside = re.sub(r"<!-- begin:(\w+) -->.*?<!-- end:\1 -->", "", text, flags=re.S)
    assert not re.search(r"\b0\.\d{2,}", outside)  # results may appear only inside the blocks
