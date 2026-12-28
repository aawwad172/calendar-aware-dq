"""Seconds per month for profiling and for scoring, and a description of this computer.

Run it alone: other work on the computer makes the times longer.
"""

import platform
import subprocess
import sys
import time
from importlib.metadata import version

import pandas as pd

from experiments.baseline_prophet import comparable_metrics, forecast
from experiments.evaluate import GENUINE, load_candidates_cached, score_one
from experiments.final_test import load_frozen
from steps.s1_load import ROOT, list_months, load_config, month_path
from steps.s2_schema import reference_schema
from steps.s3_profile import build_profile, load_profiles
from steps.s4_score import MIN_PAST_VALUES, months_before

PACKAGES = ("duckdb", "pandas", "numpy", "pyarrow", "scikit-learn", "prophet", "matplotlib")
SCORED_MONTHS = ("2025-03", "2025-07", "2025-11")


def seconds(action) -> float:
    """How long one call takes."""
    start = time.perf_counter()
    action()
    return time.perf_counter() - start


def score_from_nothing(method: str, setting: dict, month: str, genuine: dict, config: dict) -> None:
    """Score one genuine month without any stored references or forecasts."""
    columns, profile = genuine[month]
    history = load_profiles(list_months(config["months"]["history"]["start"], months_before(month, 1)))
    store = {}
    if method == "B3_prophet":
        store = {name: forecast(past, month, kind, config["seed"])
                 for name, (kind, _, past) in comparable_metrics(profile, month, history).items()
                 if len(past) >= MIN_PAST_VALUES}
    score_one(method, columns, profile, month, history, setting, config, store)


def write_environment(path) -> None:
    """CPU, memory, system and package versions."""
    def ask(*command: str) -> str:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    lines = [f"CPU: {ask('sysctl', '-n', 'machdep.cpu.brand_string')} ({ask('sysctl', '-n', 'hw.ncpu')} cores)",
             f"RAM: {int(ask('sysctl', '-n', 'hw.memsize')) // 1024**3} GB",
             f"OS: macOS {platform.mac_ver()[0]}", f"Python: {sys.version.split()[0]}",
             *(f"{p}: {version(p)}" for p in PACKAGES)]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    config = load_config()
    tables = ROOT / config["paths"]["tables"]
    write_environment(tables / "environment.txt")
    test = list_months(config["months"]["test"]["start"], config["months"]["test"]["end"])
    rows = [("profile one month", [seconds(lambda m=m: build_profile(month_path(m), m)) for m in test])]
    reference_schema()  # read once per session, so it is not counted as scoring time
    genuine = {m: load_candidates_cached(m, (), config)[GENUINE] for m in SCORED_MONTHS}
    for method, settings in load_frozen(config).items():
        score_from_nothing(method, settings["chosen"], SCORED_MONTHS[0], genuine, config)  # warm-up, not counted
        rows.append((f"score one month: {method}",
                     [seconds(lambda m=m: score_from_nothing(method, settings["chosen"], m, genuine, config))
                      for m in SCORED_MONTHS]))
    table = pd.DataFrame([{"task": t, "median_seconds": pd.Series(s).median(), "lowest": min(s),
                           "highest": max(s), "months_timed": len(s)} for t, s in rows])
    table.to_csv(tables / "runtime.csv", index=False)
    print(table.to_string())


if __name__ == "__main__":
    main()
