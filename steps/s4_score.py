"""Step 4: compare a month with recent months and with the same month last year."""

from functools import lru_cache

import numpy as np
import pandas as pd
import yaml

from steps.s1_load import ROOT
from steps.s2_schema import known_in_time
from steps.s3_profile import fill_absent_codes

MAD_TO_STD = 1.4826  # makes the MAD comparable with a standard deviation
MIN_PAST_VALUES = 4


@lru_cache
def load_metrics() -> dict:
    """Read metrics.yaml."""
    return yaml.safe_load((ROOT / "metrics.yaml").read_text())


def metric_info(name: str) -> dict | None:
    """Kind, scored flag and label of a metric, or None if it is not listed."""
    listed = load_metrics()
    if name in listed["metrics"]:
        return listed["metrics"][name]
    for prefix, info in listed["prefixes"].items():
        if name.startswith(prefix):
            code = name.removeprefix(prefix)
            return info | {"label": f"{info['label']} {code}"} if "label" in info else info
    return None


def check_scoring_allowed(month: str, config: dict) -> None:
    """Refuse to score months after last_scored_month, so the test year stays unseen."""
    last = config["months"]["last_scored_month"]
    if month > last:
        raise PermissionError(f"{month} may not be scored: last_scored_month is {last}")


def months_before(month: str, count: int) -> str:
    """The month `count` months earlier."""
    year, number = map(int, month.split("-"))
    total = year * 12 + number - 1 - count
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def mad(values: np.ndarray) -> float:
    """Median absolute deviation: the median distance from the median of these same values."""
    return float(np.median(np.abs(values - np.median(values))))


def floor_for(kind: str, reference: float, detector: dict) -> float:
    """Smallest spread we accept, so that a metric that hardly moves cannot explode the score."""
    floors = detector["floors"]
    if kind == "level":
        floor = max(floors["level_abs"], floors["level_rel"] * abs(reference))
    else:
        floor = floors[kind]
    return floor * detector["floor_scale"]


def rolling_center(past: pd.Series, k_level: int) -> float:
    """Median of the last k_level values."""
    return float(np.median(past.to_numpy()[-k_level:]))


def seasonal_expected(past: pd.Series, month: str, k_level: int) -> float | None:
    """Last year's value, moved by how much the level has changed since then.

    `past` holds only months before `month`. None if last year's months are not all available.
    """
    window = [months_before(month, 12 + i) for i in range(1, k_level + 1)]
    year_ago = months_before(month, 12)
    if not all(m in past.index for m in [year_ago, *window]):
        return None
    return float(past[year_ago] + rolling_center(past, k_level) - np.median(past[window]))


def seasonal_errors(past: pd.Series, k_level: int) -> np.ndarray:
    """How wrong the seasonal expectation was in each past month where it could be made."""
    errors = []
    for position, month in enumerate(past.index):
        if position:
            expected = seasonal_expected(past.iloc[:position], month, k_level)
            if expected is not None:
                errors.append(past.iloc[position] - expected)
    return np.array(errors)


def metric_reference(month: str, past: pd.Series, kind: str, detector: dict) -> dict:
    """What history says about one metric in one month. Does not look at the month's own value."""
    past = np.log(past) if kind == "count" else past
    k_level, k_spread = detector["k_level"], detector["k_spread"]
    errors = seasonal_errors(past, k_level)
    return {
        "center": rolling_center(past, k_level),
        "spread_r": MAD_TO_STD * mad(past.to_numpy()[-k_spread:]),
        "expected": seasonal_expected(past, month, k_level),
        # None when there are too few past errors: the rolling spread is used instead
        "spread_s": MAD_TO_STD * mad(errors[-k_spread:]) if len(errors) >= detector["n_min"] else None,
    }


def score_metric(value: float, month: str, past: pd.Series, kind: str, detector: dict,
                 reference: dict | None = None) -> dict:
    """Score one metric. `past` holds its known values in released months before `month`."""
    if np.isnan(value):
        return {"value": value, "status": "no_value"}
    if len(past) < MIN_PAST_VALUES:
        return {"value": value, "status": "not_enough_history"}
    reference = reference or metric_reference(month, past, kind, detector)

    # Counts are compared as logarithms, so equal percentage changes count equally
    to_scale, from_scale = (np.log, np.exp) if kind == "count" else (float, float)
    x, center, expected = to_scale(value), reference["center"], reference["expected"]
    spread_r = reference["spread_r"] + floor_for(kind, center, detector)
    z_r = abs(x - center) / spread_r
    result = {"value": value, "status": "scored", "expected_rolling": from_scale(center), "z_r": z_r}
    if expected is None:
        return result | {"seasonal": "seasonal_unavailable", "c": z_r}
    spread_s, note = spread_r, "rolling_spread_used"
    if reference["spread_s"] is not None:
        spread_s, note = reference["spread_s"] + floor_for(kind, expected, detector), "ok"
    z_s = abs(x - expected) / spread_s
    return result | {"seasonal": note, "expected_seasonal": from_scale(expected), "z_s": z_s,
                     "c": min(z_r, z_s)}


def registry_cover(month: str, registry: list[dict]) -> dict[str, str]:
    """Metric -> id of the registry entry that covers it in this month."""
    return {
        metric: entry["id"]
        for entry in registry
        if entry["start_month"] <= month <= entry["end_month"] and known_in_time(entry, month)
        for metric in entry["metrics"]
    }


def comparable_metrics(profile: pd.Series, month: str,
                       history: pd.DataFrame) -> dict[str, tuple[str, float, pd.Series]]:
    """Scored metrics of a month: name -> (kind, value, known past values).

    Refuses a history that contains `month` or anything later.
    """
    if len(history) and history.index.max() >= month:
        raise ValueError(f"history for {month} contains {history.index.max()}")
    table = fill_absent_codes(pd.concat([history.sort_index(), profile.to_frame(month).T]))
    result = {}
    for name in table.columns:
        info = metric_info(name)
        if not info or not info["scored"]:
            continue
        if name.startswith("share_") and not table[name].any():
            continue  # a code that has not been seen up to this month
        if table[name].isna().all():
            continue  # a column that has not existed up to this month
        result[name] = (info["kind"], float(table[name].iloc[-1]), table[name].iloc[:-1].dropna())
    return result


def score_month(profile: pd.Series, month: str, history: pd.DataFrame, registry: list[dict],
                config: dict, references: dict | None = None) -> dict:
    """Score every metric of one month and the month itself.

    `history` holds the profiles of released months. Months from `month` onward are refused.
    The month score is the largest c among metrics that no registry entry covers.
    `references` is an optional store that is filled on first use. Share it only between calls with
    the same month, history and window settings, for example many damaged copies of one month.
    """
    check_scoring_allowed(month, config)
    covered = registry_cover(month, registry)
    references = {} if references is None else references

    rows = {}
    for name, (kind, value, past) in comparable_metrics(profile, month, history).items():
        if name not in references and len(past) >= MIN_PAST_VALUES:
            references[name] = metric_reference(month, past, kind, config["detector"])
        rows[name] = score_metric(value, month, past, kind, config["detector"],
                                  references.get(name))
        rows[name] |= {"kind": kind, "registry": covered.get(name)}

    columns = ["kind", "status", "seasonal", "value", "expected_rolling", "expected_seasonal",
               "z_r", "z_s", "c", "registry"]
    metrics = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns)
    metrics = metrics.sort_values("c", ascending=False, kind="stable")
    counted = metrics.loc[metrics["registry"].isna(), "c"].dropna()
    return {
        "month": month,
        "metrics": metrics,
        "score": float(counted.iloc[0]) if len(counted) else float("nan"),
        "worst_metric": counted.index[0] if len(counted) else None,
    }
