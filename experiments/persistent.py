"""Persistent errors: the same damage six months in a row."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from experiments.evaluate import GENUINE, cut_off, load_candidates_cached, score_one
from experiments.final_test import load_frozen
from steps.s1_load import ROOT, list_months, load_config
from steps.s3_profile import fill_absent_codes, load_profiles
from steps.s4_score import months_before


def follow(method: str, role: str, scenario: str, months: list[str], config: dict) -> dict:
    """Let one method watch six damaged months in a row.

    The history starts with every genuine month before the damage. A damaged month that is
    accepted enters the history, because nobody noticed it. A flagged one (WARN or QUARANTINE
    for ours) is rejected by the reviewer and leaves a gap. The rule is the same for every method.
    The scenario 'genuine' is a control: the same months without damage. A method that flags those
    too has not noticed the damage.
    """
    setting = load_frozen(config)[method][role]
    limit = cut_off(method, setting, config)
    names = () if scenario == GENUINE else (scenario,)
    history = load_profiles(list_months(config["months"]["history"]["start"], months_before(months[0], 1)))
    caught, entered, scores, metrics = [], 0, [], []
    for month in months:
        columns, profile = load_candidates_cached(month, names, config)[scenario]
        result = score_one(method, columns, profile, month, history, setting, config, {})
        caught.append(bool(result["score"] >= limit))
        metrics.append(result["metric"])
        scores.append(round(float(result["score"]), 3))
        noticed = caught[-1] or result.get("highest_c", float("-inf")) >= limit / 2
        if not noticed:
            history = fill_absent_codes(pd.concat([history, profile.to_frame(month).T]))
            entered += 1
    return {"method": method, "settings": role, "scenario": scenario,
            "months_until_first_quarantine": caught.index(True) + 1 if any(caught) else None,
            "caught_of_six": sum(caught), "entered_history_unnoticed": entered,
            "caught_by_month": "".join("x" if c else "." for c in caught),
            "scores": " ".join(map(str, scores)), "metrics": " ".join(metrics)}


def main(dry_run_folder: Path | None = None) -> None:
    """Follow every method through every persistent error and save persistent.csv."""
    config = load_config()
    described = config["experiments"]["persistent"]
    months = list_months(described["start"], described["end"])
    if dry_run_folder:
        months = [months_before(m, 12) for m in months]
    who = [("ours", "start"), ("ours", "chosen"), ("ours", "old_rule"),
           *((m, "chosen") for m in config["experiments"]["methods"] if m != "ours")]
    with ProcessPoolExecutor(config["experiments"]["prophet_workers"]) as pool:
        jobs = [pool.submit(follow, m, r, s, months, config) for m, r in who for s in [*described["scenarios"], GENUINE]]
        table = pd.DataFrame([job.result() for job in jobs])
    table["months_until_first_quarantine"] = table["months_until_first_quarantine"].astype("Int64")
    table.to_csv((dry_run_folder or ROOT / config["paths"]["tables"]) / "persistent.csv", index=False)
    print(table.to_string())


if __name__ == "__main__":
    main(Path(sys.argv[2]) if "--dry-run" in sys.argv else None)
