"""B0, static rules: limits written once from 2022 and 2023, never updated."""

from calendar import monthrange
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

THRESHOLD = 1.0  # quarantine when the score is above this


@lru_cache
def load_rules() -> dict:
    """Read baseline_rules.yaml."""
    return yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())


def violation_shares(profile: pd.Series, month: str) -> pd.Series:
    """The profile plus the share of days without trips."""
    days = monthrange(*map(int, month.split("-")))[1]
    return pd.concat([profile, pd.Series({"days_missing_share": profile["days_missing"] / days})])


def score_rules(profile: pd.Series, month: str, reference: pd.DataFrame,
                tolerance: float) -> tuple[float, str]:
    """Largest value / limit ratio, and the rule that caused it. `reference` is 2022 and 2023."""
    rules = load_rules()
    values = violation_shares(profile, month)
    highest = pd.DataFrame({m: violation_shares(row, m) for m, row in reference.iterrows()}).max(axis=1)
    ratios = {}
    for name in rules["violation_shares"]:
        # A column that did not exist in 2022 and 2023 has no limit
        if pd.notna(values.get(name)) and pd.notna(highest.get(name)):
            ratios[name] = values[name] / max(tolerance * highest[name], rules["min_limit"])
    for column in rules["known_codes"]:
        prefix = f"share_{column}_"
        new = sum(v for n, v in profile.items()
                  if n.startswith(prefix) and pd.notna(v) and not highest.get(n, 0) > 0)
        ratios[f"new_codes_{column}"] = new / rules["min_limit"]
    daily, limits = reference["rows_per_day"], rules["rows_per_day"]
    ratios["rows_per_day"] = max(profile["rows_per_day"] / (limits["high"] * daily.max()),
                                 limits["low"] * daily.min() / profile["rows_per_day"])
    worst = max(ratios, key=ratios.get)
    return float(ratios[worst]), worst
