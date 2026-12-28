"""Score genuine and damaged months with every method, tune each one, and compare them.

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
import yaml
from sklearn.metrics import average_precision_score

from experiments.baseline_avh import score_avh
from experiments.baseline_knn import score_knn, score_knn_yoy
from experiments.baseline_prophet import forecast_month, score_prophet
from experiments.baseline_rules import THRESHOLD, score_rules
from experiments.corrupt import SCHEMA_CHANGES, experiment_scope, load_copies, scenarios
from steps.s1_load import ROOT, list_months, load_config, month_path
from steps.s2_schema import check_schema, column_families, load_registry, reference_schema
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


# ---------- one scoring function for every method ----------

def with_detector(config: dict, **changes) -> dict:
    """A copy of the config with other detector settings. tau_w stays half of tau_q."""
    changed = copy.deepcopy(config)
    changed["detector"] |= changes
    changed["detector"]["tau_w"] = changed["detector"]["tau_q"] / 2
    return changed


def cut_off(method: str, setting: dict, config: dict) -> float:
    """Score from which a month is quarantined. Ours uses >=, the baselines use >."""
    if method == "ours":
        return setting["tau_q"]
    limit = THRESHOLD if method == "B0_rules" else setting[config["experiments"]["methods"][method]["threshold"]]
    return float(np.nextafter(limit, np.inf))


def score_settings(method: str, config: dict) -> list[dict]:
    """The combinations of settings that change scores. A threshold does not, except in B0."""
    described = config["experiments"]["methods"][method]
    grid = {k: v for k, v in described["grid"].items()
            if k != described["threshold"] or method == "B0_rules"}
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def load_candidates(month: str, names: list[str], config: dict) -> dict[str, tuple[dict, pd.Series]]:
    """The genuine month and its damaged copies: name -> (columns, profile)."""
    with duckdb.connect() as con:
        columns = column_families(month_path(month), con)
    genuine = load_profiles(list_months(config["months"]["history"]["start"], month)).loc[month].dropna()
    copies = {n: (c["columns"], pd.Series(c["profile"])) for n, c in load_copies(month, names, config).items()}
    return {GENUINE: (columns, genuine)} | copies


def registries(use: str = "full") -> tuple[list[dict], list[dict]]:
    """The registry for the column check and for the scores. `use`: full, columns_only or none."""
    registry = load_registry()
    return {"full": (registry, registry), "columns_only": (registry, []), "none": ([], [])}[use]


def score_one(method: str, columns: dict, profile: pd.Series, month: str, history: pd.DataFrame,
              setting: dict, config: dict, store: dict, registry_use: str = "full") -> dict:
    """Score one version of one month with one method.

    `store` keeps fitted references between versions of the same month with the same history and
    window settings. For Prophet it holds the forecasts.
    """
    detector_settings = {k: v for k, v in setting.items() if k in config["detector"]}
    changed = with_detector(config, **detector_settings)
    if method == "ours":
        for_columns, for_scores = registries(registry_use)
        result = score_month(profile, month, history, for_scores, changed, store)
        schema_ok = check_schema(columns, month, for_columns)["schema_ok"]
        return {"score": result["score"] if schema_ok else np.inf,
                "metric": result["worst_metric"] if schema_ok else "columns",
                "highest_c": result["metrics"]["c"].max(), "metrics": result["metrics"],
                "schema_ok": schema_ok}
    check_scoring_allowed(month, config)
    # Baselines: a missing required column is a quarantine, an extra one is ignored
    if not set(reference_schema()) <= set(columns):
        return {"score": np.inf, "metric": "columns"}
    if method == "B0_rules":
        years = history.loc[:config["months"]["history"]["end"]]
        score, metric = score_rules(profile, month, years, setting["tolerance"])
    elif method == "B1_knn":
        score, metric = score_knn(profile, history, store)
    elif method == "B1_yoy":
        score, metric = score_knn_yoy(profile, month, history, store)
    elif method == "B2_avh_simplified":
        score, metric = score_avh(profile, month, history, changed["detector"])
    else:
        score, metric = score_prophet(profile, month, history, store, changed["detector"], config["seed"])
    return {"score": score, "metric": metric}


def score_method_month(method: str, month: str, names: list[str], settings: list[dict],
                       config: dict, keep_metrics: bool = False, registry_use: str = "full") -> list[dict]:
    """Score one genuine month and its damaged copies under several settings.

    The history is every genuine month before this one. That is what the baselines may use, and
    also what the `reviewed` policy gives our method, whatever its settings are.
    """
    check_scoring_allowed(month, config)
    if config["detector"]["history_policy"] != "reviewed":
        raise ValueError("this shortcut is only right for the reviewed policy")
    history = load_profiles(list_months(config["months"]["history"]["start"], months_before(month, 1)))
    forecasts = forecast_month(month, config) if method == "B3_prophet" else {}
    rows, stores = [], {}
    for setting in settings:
        store = stores.setdefault(setting.get("k_spread"), dict(forecasts))
        for name, (columns, profile) in load_candidates_cached(month, tuple(names), config).items():
            result = score_one(method, columns, profile, month, history, setting, config, store, registry_use)
            kept = {k: result[k] for k in ("score", "metric", "highest_c") if k in result}
            if keep_metrics:
                kept["metrics"] = result["metrics"]
            rows.append(setting | {"month": month, "scenario": name} | kept)
    return rows


_candidates: dict = {}


def load_candidates_cached(month: str, names: tuple[str, ...], config: dict) -> dict:
    """Read the copies of a month once per process, because every setting uses them again."""
    if (month, names) not in _candidates:
        _candidates.clear()
        _candidates[month, names] = load_candidates(month, list(names), config)
    return _candidates[month, names]


# ---------- tuning ----------

def measure(method: str, scores: pd.DataFrame, setting: dict, config: dict) -> dict:
    """All headline numbers of one method with one setting."""
    limit = cut_off(method, setting, config)
    genuine, _ = split(scores)
    no_schema = scores[~scores["scenario"].isin(SCHEMA_CHANGES)]
    alarms = genuine["score"] >= limit
    review = alarms | (genuine["highest_c"] >= limit / 2) if method == "ours" else alarms
    return {
        "paired_f1": round(paired_f1(scores, limit), 12),  # equal results must compare as equal
        "paired_f1_without_schema_errors": paired_f1(no_schema, limit),
        "false_alarms": int(alarms.sum()),
        "reviews": int(review.sum()),
        "genuine_months": len(genuine),
        "average_precision": average_precision(scores),
        "average_precision_without_schema_errors": average_precision(no_schema),
    }


def part_for(method: str, scores: pd.DataFrame, setting: dict, config: dict) -> pd.DataFrame:
    """The rows scored with this setting."""
    for name in score_settings(method, config)[0]:
        scores = scores[scores[name] == setting[name]]
    return scores


def tune(method: str, scores: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Measure every combination of the grid, highest paired F1 first, and mark the chosen one.

    Rule: among settings within f1_margin of the best paired F1, take the fewest reviews, then
    fewer false alarms, then the higher threshold. If still equal, the higher average precision.
    """
    described = config["experiments"]["methods"][method]
    grid, threshold = described["grid"], described["threshold"]
    rows = []
    for values in product(*grid.values()):
        setting = dict(zip(grid, values))
        rows.append(setting | measure(method, part_for(method, scores, setting, config), setting, config))
    table = pd.DataFrame(rows).sort_values(
        ["paired_f1", "false_alarms", threshold, "average_precision"],
        ascending=[False, True, False, False]).reset_index(drop=True)
    margin = config["experiments"]["f1_margin"]
    table["within_margin"] = table["paired_f1"] >= table["paired_f1"].max() - margin - 1e-12
    order = table[table["within_margin"]].sort_values(
        ["reviews", "false_alarms", threshold, "average_precision"], ascending=[True, True, False, False])
    table["chosen"] = table.index == order.index[0]
    return table


def edge_check(chosen: dict, grid: dict) -> list[dict]:
    """Whether each chosen value is the lowest or highest value of its grid."""
    return [{"setting": name, "chosen": chosen[name], "grid": " ".join(map(str, values)),
             "edge": {min(values): "lowest", max(values): "highest"}.get(chosen[name], "no")}
            for name, values in grid.items()]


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


def score_all(method: str, months: list[str], names: list[str], config: dict,
              pool: ProcessPoolExecutor) -> list:
    """Start scoring all months with one method. Returns the running jobs."""
    settings = score_settings(method, config)
    return [pool.submit(score_method_month, method, m, names, settings, config) for m in months]


def genuine_table(scores: pd.DataFrame, method: str, setting: dict, config: dict) -> pd.DataFrame:
    """Score, decision and responsible metric for each genuine month."""
    limit = cut_off(method, setting, config)
    genuine = split(scores)[0].copy()
    warned = genuine["highest_c"] >= limit / 2 if method == "ours" else False
    genuine["decision"] = np.select([genuine["score"] >= limit, warned], ["QUARANTINE", "WARN"], "ACCEPT")
    genuine["threshold"] = round(limit, 6)  # hides the tiny step that turns ">" into ">="
    return genuine[["month", "decision", "score", "threshold", "metric"]]


def main(quick: bool = False) -> None:
    """Tune every method on 2024 and save every table. Does not freeze the settings."""
    config = load_config()
    prefix = "quick_" if quick else ""
    tables = ROOT / config["paths"]["tables"]
    months, names = experiment_scope("tuning", config, quick)
    methods = config["experiments"]["methods"]
    with ProcessPoolExecutor(config["experiments"]["workers"]) as pool:
        jobs = {method: score_all(method, months, names, config, pool) for method in methods}
        scores = {method: pd.DataFrame([row for job in running for row in job.result()])
                  for method, running in jobs.items()}

    compared, recalls, flags, edges, chosen_settings = [], [], [], [], {}
    for method, described in methods.items():
        scores[method].to_csv(tables / f"{prefix}{method}_2024_scores.csv", index=False)
        tuning = tune(method, scores[method], config)
        tuning.to_csv(tables / f"{prefix}{method}_2024_tuning.csv", index=False)
        grid = described["grid"]
        chosen = {k: tuning.loc[tuning["chosen"], k].item() for k in grid}
        chosen_settings[method] = chosen
        edges += [{"method": method} | row for row in edge_check(chosen, grid)]
        roles = {"start": described["start"], "chosen": chosen}
        if "old_rule" in described:
            roles["old_rule"] = described["old_rule"]
        for role, setting in roles.items():
            labels = {"method": method, "settings": role,
                      "values": ", ".join(f"{k}={v:g}" for k, v in setting.items())}
            part = part_for(method, scores[method], setting, config)
            compared.append(labels | measure(method, part, setting, config))
            recall = recall_by_scenario(part, cut_off(method, setting, config), config).reset_index()
            recalls.append(recall.assign(method=method, settings=role))
            flags.append(genuine_table(part, method, setting, config).assign(method=method, settings=role))

    pd.DataFrame(compared).to_csv(tables / f"{prefix}comparison_2024.csv", index=False)
    pd.DataFrame(edges).to_csv(tables / f"{prefix}grid_edges_2024.csv", index=False)
    pd.concat(flags).to_csv(tables / f"{prefix}genuine_months_2024.csv", index=False)
    recall = pd.concat(recalls)
    recall.to_csv(tables / f"{prefix}recall_2024.csv", index=False)
    for column in ("caught", "caught_other_months"):
        wide = recall[recall["settings"] == "chosen"].pivot(index="scenario", columns="method", values=column)
        wide = wide.loc[[n for n in scenarios(config) if n in wide.index], list(methods)]
        wide.to_csv(tables / f"{prefix}recall_2024_chosen_{column}.csv")
    (tables / f"{prefix}chosen_settings_2024.yaml").write_text(
        yaml.safe_dump(chosen_settings, sort_keys=False))

    chosen = chosen_settings["ours"]
    pair = {k: v for k, v in chosen.items() if k != "tau_q"}
    with ProcessPoolExecutor(config["experiments"]["workers"]) as pool:
        jobs = [pool.submit(score_method_month, "ours", m, names, [pair], config, True) for m in months]
        detailed = pd.DataFrame([row for job in jobs for row in job.result()])
    misses = explain_misses(detailed, chosen["tau_q"])
    misses.to_csv(tables / f"{prefix}ours_2024_misses.csv", index=False)
    summarise_misses(misses).to_csv(tables / f"{prefix}ours_2024_misses_summary.csv")
    print(pd.DataFrame(compared).to_string())


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
