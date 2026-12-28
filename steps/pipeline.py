"""Run all steps over months in time order."""

import copy

import duckdb
import pandas as pd
import yaml

from steps.s1_load import ROOT, list_months, load_config, month_path
from steps.s2_schema import check_schema, column_families, load_registry
from steps.s3_profile import load_profiles
from steps.s4_score import check_scoring_allowed, score_month
from steps.s5_decide import decide, release
from steps.s6_report import write_report


def with_frozen_settings(config: dict) -> dict:
    """The config with the frozen detector settings, chosen on 2024."""
    path = ROOT / config["paths"]["tables"] / "frozen_settings.yaml"
    changed = copy.deepcopy(config)
    changed["detector"] |= yaml.safe_load(path.read_text())["methods"]["ours"]["chosen"]
    return changed


def score_in_order(months: list[str], profiles: pd.DataFrame, schemas: dict[str, dict],
                   registry: list[dict], config: dict) -> list[dict]:
    """Score and decide each month, letting it see only released months before it.

    Profiles of months before the first one in `months` are trusted history.
    """
    months = sorted(months)
    for month in months:
        check_scoring_allowed(month, config)
    detector = config["detector"]
    released = [m for m in profiles.index if m < months[0]]
    results = []
    for month in months:
        result = score_month(profiles.loc[month], month, profiles.loc[released], registry, config)
        result["schema"] = schemas[month]
        result["decision"] = decide(schemas[month]["schema_ok"], result["score"],
                                    result["metrics"], detector)
        enters, reviewed = release(result["decision"], detector["history_policy"])
        result |= {"entered_history": enters, "needed_review": reviewed}
        if enters:
            released.append(month)
        results.append(result)
    return results


def run_pipeline(months: list[str], config: dict) -> list[dict]:
    """Load, check, profile, score, decide and report these months, in time order.

    Every month from the end of the trusted history is processed, because earlier decisions
    affect later ones. Only the requested months are reported and returned.
    """
    last = max(months)
    check_scoring_allowed(last, config)
    trusted = config["months"]["history"]
    scored = [m for m in list_months(trusted["start"], last) if m > trusted["end"]]
    if not set(months) <= set(scored):
        raise ValueError(f"months up to {trusted['end']} are trusted history and are not scored")

    registry = load_registry()
    with duckdb.connect() as con:
        schemas = {m: check_schema(column_families(month_path(m), con), m, registry)
                   for m in scored}
    profiles = load_profiles(list_months(trusted["start"], last))
    results = [r for r in score_in_order(scored, profiles, schemas, registry, config)
               if r["month"] in months]
    for result in results:
        write_report(result, config)
    return results


def summary_table(results: list[dict]) -> pd.DataFrame:
    """One row per month: decision, score, and the worst metric with both expectations."""
    rows = []
    for result in results:
        worst = result["worst_metric"]
        row = {"month": result["month"], "decision": result["decision"], "score": result["score"],
               "worst_metric": worst}
        if worst:
            row |= result["metrics"].loc[
                worst, ["value", "expected_rolling", "expected_seasonal", "z_r", "z_s"]].to_dict()
        rows.append(row | {"needed_review": result["needed_review"]})
    return pd.DataFrame(rows).set_index("month")


if __name__ == "__main__":
    config = with_frozen_settings(load_config())
    first, last = config["months"]["tuning"]["start"], config["months"]["last_scored_month"]
    print(summary_table(run_pipeline(list_months(first, last), config)).to_string())
