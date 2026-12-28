"""Score genuine and damaged months, measure how well a method separates them, and tune ours.

Every method is reduced to one table with the columns month, scenario and score, where the
scenario of an untouched month is 'genuine'. A schema problem has an infinite score.
"""

import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments.corrupt import SCHEMA_CHANGES, experiment_scope, load_copies, scenarios
from steps.s1_load import ROOT, list_months, load_config, month_path
from steps.s2_schema import check_schema, column_families, load_registry
from steps.s3_profile import load_profiles
from steps.s4_score import check_scoring_allowed, months_before, score_month

GENUINE = "genuine"


# ---------- measures, the same for every method ----------

def split(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genuine rows and damaged rows."""
    genuine = scores["scenario"] == GENUINE
    return scores[genuine], scores[~genuine]


def f1_by_scenario(scores: pd.DataFrame, threshold: float) -> pd.Series:
    """F1 of each scenario: its damaged copies against the genuine months."""
    genuine, damaged = split(scores)
    false_alarms = (genuine["score"] >= threshold).sum()
    caught = (damaged["score"] >= threshold).groupby(damaged["scenario"])
    found, total = caught.sum(), caught.count()
    return 2 * found / (2 * found + false_alarms + (total - found))


def paired_f1(scores: pd.DataFrame, threshold: float) -> float:
    """Main measure: the average F1 over the scenarios."""
    return float(f1_by_scenario(scores, threshold).mean())


def average_precision(scores: pd.DataFrame) -> float:
    """Average precision per scenario, then averaged. Needs no threshold."""
    genuine, damaged = split(scores)
    results = []
    for _, copies in damaged.groupby("scenario"):
        values = np.concatenate([genuine["score"], copies["score"]])
        labels = np.repeat([0, 1], [len(genuine), len(copies)])
        results.append(average_precision_score(labels, np.nan_to_num(values, posinf=1e300)))
    return float(np.mean(results))


def recall_by_scenario(scores: pd.DataFrame, threshold: float, config: dict) -> pd.DataFrame:
    """Caught copies and recall for each error type and intensity.

    A genuine month that is already flagged is also flagged when damaged, so its copies count as
    caught without showing any detection. `recall_other_months` leaves those months out.
    """
    genuine, damaged = split(scores)
    flagged = set(genuine.loc[genuine["score"] >= threshold, "month"])
    other = damaged[~damaged["month"].isin(flagged)]
    listed = scenarios(config)
    grouped = (damaged["score"] >= threshold).groupby(damaged["scenario"])
    table = pd.DataFrame({"caught": grouped.sum(), "copies": grouped.count()})
    table["recall"] = table["caught"] / table["copies"]
    others = (other["score"] >= threshold).groupby(other["scenario"])
    table["caught_other_months"], table["other_months"] = others.sum(), others.count()
    table["recall_other_months"] = table["caught_other_months"] / table["other_months"]
    table.insert(0, "error", [listed[s][0] for s in table.index])
    table.insert(1, "share_of_rows", [listed[s][1] for s in table.index])
    return table.loc[[s for s in listed if s in table.index]]


# ---------- our method ----------

def with_detector(config: dict, **changes) -> dict:
    """A copy of the config with other detector settings. tau_w stays half of tau_q."""
    changed = copy.deepcopy(config)
    changed["detector"] |= changes
    changed["detector"]["tau_w"] = changed["detector"]["tau_q"] / 2
    return changed


def score_ours_month(month: str, names: list[str], settings: list[dict], config: dict,
                     keep_metrics: bool = False) -> list[dict]:
    """Score one genuine month and its damaged copies under several (k_spread, floor_scale) pairs.

    With the `reviewed` policy every genuine month is released, so the history is every genuine
    month before this one, whatever the settings are.
    """
    check_scoring_allowed(month, config)
    if config["detector"]["history_policy"] != "reviewed":
        raise ValueError("this shortcut is only right for the reviewed policy")
    profiles = load_profiles(list_months(config["months"]["history"]["start"], month))
    history = profiles.loc[:months_before(month, 1)]
    registry = load_registry()


    with duckdb.connect() as con:
        columns = {GENUINE: column_families(month_path(month), con)}
    candidates = {GENUINE: profiles.loc[month].dropna()}
    for name, content in load_copies(month, names, config).items():
        columns[name], candidates[name] = content["columns"], pd.Series(content["profile"])
    schema_ok = {n: check_schema(c, month, registry)["schema_ok"] for n, c in columns.items()}

    rows, references = [], {}
    for setting in settings:
        changed = with_detector(config, **setting)
        shared = references.setdefault(setting["k_spread"], {})
        for name, profile in candidates.items():
            result = score_month(profile, month, history, registry, changed, shared)
            row = setting | {
                "month": month, "scenario": name,
                "score": result["score"] if schema_ok[name] else np.inf,
                "highest_c": result["metrics"]["c"].max(),
                "worst_metric": result["worst_metric"],
                "scored_metrics": int((result["metrics"]["status"] == "scored").sum()),
            }
            rows.append(row | ({"metrics": result["metrics"]} if keep_metrics else {}))
    return rows


def score_ours(months: list[str], names: list[str], settings: list[dict], config: dict,
               keep_metrics: bool = False) -> pd.DataFrame:
    """Score all months under all settings, several months at a time."""
    with ProcessPoolExecutor(config["experiments"]["workers"]) as pool:
        jobs = [pool.submit(score_ours_month, m, names, settings, config, keep_metrics)
                for m in months]
        return pd.DataFrame([row for job in jobs for row in job.result()])


def measure_ours(scores: pd.DataFrame, tau_q: float) -> dict:
    """All headline numbers of one setting."""
    genuine, _ = split(scores)
    no_schema = scores[~scores["scenario"].isin(SCHEMA_CHANGES)]
    alarms = genuine["score"] >= tau_q
    return {
        "paired_f1": paired_f1(scores, tau_q),
        "paired_f1_without_schema_errors": paired_f1(no_schema, tau_q),
        "false_alarms": int(alarms.sum()),
        "months_needing_review": int((alarms | (genuine["highest_c"] >= tau_q / 2)).sum()),
        "genuine_months": len(genuine),
        "average_precision": average_precision(scores),
        "average_precision_without_schema_errors": average_precision(no_schema),
    }


def tune_ours(scores: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Every combination of the grid, best first.

    Order: paired F1, then fewer false alarms, then the higher threshold. If combinations are
    still equal, the one with the higher average precision comes first.
    """
    rows = []
    for (k_spread, floor_scale), part in scores.groupby(["k_spread", "floor_scale"]):
        for tau_q in config["experiments"]["grid_ours"]["tau_q"]:
            rows.append({"k_spread": k_spread, "floor_scale": floor_scale, "tau_q": tau_q}
                        | measure_ours(part, tau_q))
    table = pd.DataFrame(rows)
    table["paired_f1"] = table["paired_f1"].round(12)  # equal scores must compare as equal
    order = ["paired_f1", "false_alarms", "tau_q", "average_precision"]
    return table.sort_values(order, ascending=[False, True, False, False]).reset_index(drop=True)


def edge_check(chosen: dict, grid: dict) -> pd.DataFrame:
    """Whether each chosen value is the lowest or highest value of its grid."""
    return pd.DataFrame([
        {"setting": name, "chosen": chosen[name], "grid": " ".join(map(str, values)),
         "edge": {min(values): "lowest", max(values): "highest"}.get(chosen[name], "no")}
        for name, values in grid.items()])


def explain_misses(detailed: pd.DataFrame, tau_q: float) -> pd.DataFrame:
    """For each scenario with misses: the metric whose score moved most, and how far it got."""
    genuine = detailed[detailed["scenario"] == GENUINE].set_index("month")["metrics"]
    rows = []
    _, damaged = split(detailed)
    for _, row in damaged[damaged["score"] < tau_q].iterrows():
        before, after = genuine[row["month"]], row["metrics"]
        # Metrics are compared by z_R + z_S, which shows a move even when only one reference sees it
        moved = ((after["z_r"] + after["z_s"]) - (before["z_r"] + before["z_s"]).reindex(after.index)).abs()
        name = moved.idxmax()
        rows.append({"scenario": row["scenario"], "month": row["month"], "month_score": row["score"],
                     "most_moved_metric": name, "genuine_value": before["value"].get(name),
                     "damaged_value": after.loc[name, "value"], "z_r": after.loc[name, "z_r"],
                     "z_s": after.loc[name, "z_s"], "c": after.loc[name, "c"], "needed": tau_q})
    return pd.DataFrame(rows)


def summarise_misses(misses: pd.DataFrame) -> pd.DataFrame:
    """One row per scenario: how many copies were missed, and typical values of the moved metric."""
    grouped = misses.groupby("scenario")
    usual = grouped["most_moved_metric"].agg(lambda names: names.mode()[0])
    same = misses[misses["most_moved_metric"] == misses["scenario"].map(usual)]
    values = same.groupby("scenario")[["genuine_value", "damaged_value", "z_r", "z_s", "c", "needed"]]
    return pd.DataFrame({"missed": grouped.size(), "usual_metric": usual}).join(values.median())


def main(quick: bool = False) -> None:
    """Tune our method on 2024 and save every table. Does not freeze the settings."""
    config = load_config()
    prefix = "quick_" if quick else ""
    tables = ROOT / config["paths"]["tables"]
    months, names = experiment_scope("tuning", config, quick)
    grid = config["experiments"]["grid_ours"]
    pairs = [{"k_spread": k, "floor_scale": f} for k, f in product(grid["k_spread"], grid["floor_scale"])]

    scores = score_ours(months, names, pairs, config)
    scores.to_csv(tables / f"{prefix}ours_2024_scores.csv", index=False)
    tuning = tune_ours(scores, config)
    tuning.to_csv(tables / f"{prefix}ours_2024_tuning.csv", index=False)

    start = {name: config["detector"][name] for name in grid}
    chosen = {name: tuning.loc[0, name].item() for name in grid}
    edge_check(chosen, grid).to_csv(tables / f"{prefix}ours_2024_grid_edges.csv", index=False)
    compared = {}
    for label, setting in (("starting", start), ("tuned", chosen)):
        same = (tuning[list(grid)] == pd.Series(setting)).all(axis=1)
        compared[label] = tuning[same].iloc[0]
    pd.DataFrame(compared).to_csv(tables / f"{prefix}ours_2024_comparison.csv", index_label="measure")

    pair = {name: chosen[name] for name in ("k_spread", "floor_scale")}
    detailed = score_ours(months, names, [pair], config, keep_metrics=True)
    for label, setting in (("starting", start), ("tuned", chosen)):
        part = scores[(scores["k_spread"] == setting["k_spread"])
                      & (scores["floor_scale"] == setting["floor_scale"])]
        recall_by_scenario(part, setting["tau_q"], config).to_csv(
            tables / f"{prefix}ours_2024_recall_{label}.csv")
        genuine, _ = split(part)
        genuine = genuine[["month", "score", "highest_c", "worst_metric", "scored_metrics"]].copy()
        genuine["decision"] = np.select(
            [genuine["score"] >= setting["tau_q"], genuine["highest_c"] >= setting["tau_q"] / 2],
            ["QUARANTINE", "WARN"], "ACCEPT")
        genuine.to_csv(tables / f"{prefix}ours_2024_genuine_{label}.csv", index=False)
    misses = explain_misses(detailed, chosen["tau_q"])
    misses.to_csv(tables / f"{prefix}ours_2024_misses.csv", index=False)
    summarise_misses(misses).to_csv(tables / f"{prefix}ours_2024_misses_summary.csv")
    genuine, _ = split(detailed)
    counted = pd.concat([m.loc[m["status"] == "scored", "kind"] for m in genuine["metrics"]])
    counted = counted.rename_axis("metric").reset_index().groupby(["metric", "kind"]).size()
    counted.rename("months_scored").to_csv(tables / f"{prefix}ours_2024_scored_metrics.csv")
    print(pd.DataFrame(compared).to_string())


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
