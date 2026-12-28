"""Ablation: change one part of our method at a time, with everything else as frozen."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.corrupt import experiment_scope
from experiments.evaluate import (GENUINE, average_precision, load_candidates_cached, paired_f1,
                                  score_one, split)
from experiments.final_test import load_frozen
from steps.s1_load import ROOT, list_months, load_config
from steps.s3_profile import load_profiles
from steps.s5_decide import ACCEPT, QUARANTINE, WARN, release

VARIANTS = {
    "full method": {},
    "rolling only": {"group": "1 references", "compare": "z_r"},
    "seasonal only": {"group": "1 references", "compare": "z_s"},
    "no registry": {"group": "2 registry", "registry": "none"},
    "registry for columns only": {"group": "2 registry", "registry": "columns_only"},
    "k_spread 3": {"group": "3 window", "setting": {"k_spread": 3}},
    "k_spread 12": {"group": "3 window", "setting": {"k_spread": 12}},
    "policy auto_warn": {"group": "4 history", "policy": "auto_warn"},
    "policy never": {"group": "4 history", "policy": "never"},
    "either comparison warns": {"group": "5 warning", "warn_on": "either"},
}


def judge(result: dict, variant: dict, setting: dict) -> dict:
    """Score and decision under a variant, from the scores of every metric."""
    metrics = result["metrics"]
    used = metrics[variant.get("compare", "c")]
    score = used[metrics["registry"].isna()].max() if result["schema_ok"] else np.inf
    warned = metrics[["z_r", "z_s"]].max(axis=1) if variant.get("warn_on") == "either" else used
    decision = (QUARANTINE if score >= setting["tau_q"]
                else WARN if (warned >= setting["tau_w"]).any() else ACCEPT)
    return {"score": score, "decision": decision}


def released_months(variant: dict, setting: dict, last: str, config: dict) -> list[str]:
    """Genuine months in the history at the end, deciding each month from January 2024 in order."""
    trusted = config["months"]["history"]
    months = list_months(trusted["start"], last)
    profiles = load_profiles(months)
    released = [m for m in months if m <= trusted["end"]]
    for month in months[len(released):]:
        columns, profile = load_candidates_cached(month, (), config)[GENUINE]
        result = score_one("ours", columns, profile, month, profiles.loc[released], setting, config, {},
                           variant.get("registry", "full"))
        if release(judge(result, variant, setting)["decision"], variant.get("policy", "reviewed"))[0]:
            released.append(month)
    return released


def score_variant_month(variant: dict, setting: dict, month: str, released: list[str],
                        names: list[str], config: dict) -> list[dict]:
    """Score one genuine month and its damaged copies with the history of this variant."""
    history = load_profiles([m for m in released if m < month])
    store: dict = {}
    return [{"month": month, "scenario": name}
            | judge(score_one("ours", columns, profile, month, history, setting, config, store,
                              variant.get("registry", "full")), variant, setting)
            for name, (columns, profile) in load_candidates_cached(month, tuple(names), config).items()]


def main(period: str = "test", folder: Path | None = None) -> None:
    """Run every variant on the period and save ablation.csv."""
    config = load_config()
    months, names = experiment_scope(period, config)
    chosen = load_frozen(config)["ours"]["chosen"]
    settings = {name: chosen | v.get("setting", {}) for name, v in VARIANTS.items()}
    with ProcessPoolExecutor(config["experiments"]["prophet_workers"]) as pool:
        histories = {n: pool.submit(released_months, v, settings[n], months[-1], config)
                     for n, v in VARIANTS.items()}
        histories = {n: job.result() for n, job in histories.items()}
        jobs = {n: [pool.submit(score_variant_month, v, settings[n], m, histories[n], names, config)
                    for m in months] for n, v in VARIANTS.items()}
        scores = {n: pd.DataFrame([r for job in running for r in job.result()]) for n, running in jobs.items()}
    rows = []
    for name, variant in VARIANTS.items():
        genuine, _ = split(scores[name])
        tau_q = settings[name]["tau_q"]
        policy_months = list_months(config["months"]["tuning"]["start"], months[-1])
        rows.append({
            "variant": name, "group": variant.get("group", "0 full method"),
            "paired_f1": paired_f1(scores[name], tau_q),
            "false_alarms": int(genuine["decision"].eq(QUARANTINE).sum()),
            "alerts": int(genuine["decision"].ne(ACCEPT).sum()), "genuine_months": len(genuine),
            "average_precision": average_precision(scores[name]),
            "months_kept_out_since_2024": len(set(policy_months) - set(histories[name])),
        })
    table = pd.DataFrame(rows)
    table.to_csv((folder or ROOT / config["paths"]["tables"]) / "ablation.csv", index=False)
    print(table.to_string())


if __name__ == "__main__":
    main("tuning", Path(sys.argv[2])) if "--dry-run" in sys.argv else main()
