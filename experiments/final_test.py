"""The main test: every method with its frozen settings, on months that were not used for tuning."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.baseline_knn import column_statistics, yearly_changes
from experiments.baseline_prophet import forecast_month
from experiments.baseline_rules import load_rules, violation_shares
from experiments.corrupt import experiment_scope, extra_scenarios, scenarios
from experiments.evaluate import (GENUINE, cut_off, genuine_table, measure, recall_by_scenario,
                                  score_method_month, split)
from steps.s1_load import ROOT, list_months, load_config
from steps.s3_profile import load_profiles
from steps.s4_score import metric_info, months_before

MAIN = "ours | chosen"
RESAMPLES = 2000


def load_frozen(config: dict) -> dict:
    """The frozen settings of every method."""
    return yaml.safe_load((ROOT / config["paths"]["tables"] / "frozen_settings.yaml").read_text())["methods"]


def runs(frozen: dict) -> dict[str, dict]:
    """Everything in the main table: name -> method, settings and use of the registry."""
    ours = frozen["ours"]
    listed = {
        "ours | start": {"method": "ours", "setting": ours["start"]},
        MAIN: {"method": "ours", "setting": ours["chosen"]},
        "ours | chosen, no registry": {"method": "ours", "setting": ours["chosen"], "registry": "none"},
        "ours | chosen, registry for columns only": {"method": "ours", "setting": ours["chosen"],
                                                     "registry": "columns_only"},
        "ours | old rule": {"method": "ours", "setting": ours["old_rule"]},
    }
    order = ["B0_rules", "B1_knn", "B1_yoy", "B2_avh_simplified", "B3_prophet"]
    for method in order:
        for role in ("start", "chosen"):
            listed[f"{method} | {role}"] = {"method": method, "setting": frozen[method][role]}
    return {name: {"registry": "full"} | run for name, run in listed.items()}


def score_runs(listed: dict[str, dict], months: list[str], names: list[str], config: dict) -> pd.DataFrame:
    """Score every run on every month, several at a time."""
    with ProcessPoolExecutor(config["experiments"]["prophet_workers"]) as pool:
        jobs = {(name, month): pool.submit(score_method_month, run["method"], month, names,
                                           [run["setting"]], config, False, run["registry"])
                for month in months for name, run in listed.items()}
        rows = [{"run": name} | row for (name, _), job in jobs.items() for row in job.result()]
    table = pd.DataFrame(rows)
    return table.reindex(columns=["run", "month", "scenario", "score", "metric", "highest_c"])


def resampled_f1(scores: pd.DataFrame, limit: float, months: list[str], draws: np.ndarray) -> np.ndarray:
    """Paired F1 of each resample. `draws` says how often each month was drawn (resample x month).

    Drawing a month takes its genuine version and all its damaged copies together.
    """
    genuine, damaged = split(scores)
    alarms = genuine.set_index("month")["score"].reindex(months) >= limit
    caught = damaged.pivot(index="month", columns="scenario", values="score").reindex(months) >= limit
    found = draws @ caught.to_numpy(float)                       # resample x scenario
    false_alarms = (draws @ alarms.to_numpy(float))[:, None]
    missed = draws.sum(axis=1)[:, None] - found
    return (2 * found / (2 * found + false_alarms + missed)).mean(axis=1)


def uncertainty_table(scores: pd.DataFrame, listed: dict, months: list[str], config: dict) -> pd.DataFrame:
    """95% range of each paired F1, and of the difference between ours and each other run."""
    rng = np.random.default_rng(config["seed"])
    picks = rng.integers(0, len(months), size=(RESAMPLES, len(months)))
    draws = np.stack([np.bincount(p, minlength=len(months)) for p in picks]).astype(float)
    results = {name: resampled_f1(scores[scores["run"] == name],
                                  cut_off(run["method"], run["setting"], config), months, draws)
               for name, run in listed.items()}
    once = np.ones((1, len(months)))
    actual = {name: resampled_f1(scores[scores["run"] == name],
                                 cut_off(run["method"], run["setting"], config), months, once)[0]
              for name, run in listed.items()}
    rows = []
    for name, values in results.items():
        difference = results[MAIN] - values
        low, high = np.percentile(values, [2.5, 97.5])
        d_low, d_high = np.percentile(difference, [2.5, 97.5])
        rows.append({"run": name, "paired_f1": actual[name], "low": low, "high": high,
                     "ours_minus_this": actual[MAIN] - actual[name], "difference_low": d_low,
                     "difference_high": d_high,
                     "clear_difference": "no" if d_low <= 0 <= d_high else "yes"})
    return pd.DataFrame(rows)


def explain_flag(run: dict, month: str, metric: str, config: dict) -> dict:
    """The observed value of the responsible metric, and what the method compared it with."""
    if metric == "columns":
        return {"observed": np.nan, "compared_with": "an extra column that is not in the registry"}
    table = load_profiles(list_months(config["months"]["history"]["start"], month))
    history, profile = table.iloc[:-1], table.loc[month].dropna()
    method, setting = run["method"], run["setting"]
    if method == "ours":
        row = score_method_month("ours", month, [], [setting], config, True, run["registry"])[0]
        found = row["metrics"].loc[metric]
        last_year = "not available" if pd.isna(found["z_s"]) else f"{found['expected_seasonal']:.5g}"
        return {"observed": found["value"],
                "compared_with": f"recent months {found['expected_rolling']:.5g}, last year {last_year}"}
    if method == "B0_rules":
        years = history.loc[:config["months"]["history"]["end"]]
        if metric.startswith("new_codes_"):
            column = metric.removeprefix("new_codes_")
            shares = [c for c in table if c.startswith(f"share_{column}_") and not years.get(c, pd.Series(0.0)).any()]
            return {"observed": float(table.loc[month, shares].sum()),
                    "compared_with": f"limit {load_rules()['min_limit']} for codes not seen in 2022 and 2023"}
        if metric == "rows_per_day":
            return {"observed": profile[metric], "compared_with":
                    f"allowed {0.8 * years[metric].min():.5g} to {1.2 * years[metric].max():.5g}"}
        highest = max(violation_shares(r, m)[metric] for m, r in years.iterrows())
        return {"observed": violation_shares(profile, month)[metric],
                "compared_with": f"limit {max(setting['tolerance'] * highest, load_rules()['min_limit']):.5g}"}
    if method in ("B1_knn", "B1_yoy"):
        if method == "B1_knn":
            now, past = column_statistics(profile.to_frame("now").T), column_statistics(history)
        else:
            now, past = yearly_changes(profile, month, history)
        word = "past months" if method == "B1_knn" else "past yearly changes"
        return {"observed": now[metric].iloc[0],
                "compared_with": f"{word} {past[metric].min():.5g} to {past[metric].max():.5g}"}
    is_count = metric_info(metric)["kind"] == "count"
    if method == "B2_avh_simplified":
        past = history[metric].dropna()
        past = np.log(past) if is_count else past
        center = past.mean()
    else:
        center = forecast_month(month, config)[metric]["forecast"]
    center = np.exp(center) if is_count else center
    word = "mean of past months" if method == "B2_avh_simplified" else "forecast"
    return {"observed": profile[metric], "compared_with": f"{word} {center:.5g}"}


def main(period: str = "test", prefix: str = "", folder: Path | None = None) -> None:
    """Score the period and write all tables. `period` 'tuning' is a dry run on 2024."""
    config = load_config()
    target = folder or ROOT / config["paths"]["tables"]
    year = config["months"][period]["start"][:4]
    months, names = experiment_scope(period, config)
    extra = list(extra_scenarios(config))
    listed = runs(load_frozen(config))
    events = set(yaml.safe_load((ROOT / "events.yaml").read_text())["months"])

    everything = score_runs(listed, months, names + extra, config)
    everything.to_csv(target / f"{prefix}all_scores_{year}.csv", index=False)
    scores = everything[~everything["scenario"].isin(extra)]

    main_rows, recalls, genuine_rows = [], [], []
    for name, run in listed.items():
        part, limit = scores[scores["run"] == name], cut_off(run["method"], run["setting"], config)
        values = ", ".join(f"{k}={v:g}" for k, v in run["setting"].items())
        measured = measure(run["method"], part, run["setting"], config)
        main_rows.append({"run": name, "values": values} | measured
                         | {"alert_rate": measured["reviews"] / measured["genuine_months"]})
        recalls.append(recall_by_scenario(part, limit, config).reset_index().assign(run=name))
        genuine = genuine_table(part, run["method"], run["setting"], config)
        genuine_rows.append(genuine.assign(run=name, event_month=genuine["month"].isin(events)))
    main_table = pd.DataFrame(main_rows)
    main_table.to_csv(target / f"{prefix}main_comparison.csv", index=False)
    recall = pd.concat(recalls)
    recall.to_csv(target / f"{prefix}recall_by_corruption.csv", index=False)
    genuine = pd.concat(genuine_rows)
    genuine.to_csv(target / f"{prefix}genuine_months_{year}.csv", index=False)

    flagged = genuine["decision"].eq("QUARANTINE")
    alarms = genuine.assign(flagged=flagged).groupby(["run", "event_month"], sort=False)["flagged"]
    alarms = alarms.agg(["sum", "count"]).unstack()
    pd.DataFrame({
        "false_alarms": alarms["sum"].sum(axis=1), "months": alarms["count"].sum(axis=1),
        "false_alarms_event_months": alarms["sum"][True], "event_months": alarms["count"][True],
        "false_alarms_other_months": alarms["sum"][False], "other_months": alarms["count"][False],
    }).loc[list(listed)].to_csv(target / f"{prefix}false_alarms.csv", index_label="run")
    details = [row | explain_flag(listed[row["run"]], row["month"], row["metric"], config)
               for row in genuine[flagged].to_dict(orient="records")]
    pd.DataFrame(details, columns=["run", "month", "metric", "observed", "compared_with", "score",
                                   "threshold", "event_month"]).to_csv(
        target / f"{prefix}flagged_genuine_{year}.csv", index=False)

    uncertainty_table(scores, listed, months, config).to_csv(
        target / f"{prefix}uncertainty_{year}.csv", index=False)

    # Extra test: km as in the 35 scenarios (unrounded) against km rounded to 2 decimals
    rounded_rows = []
    for name, run in listed.items():
        part, limit = everything[everything["run"] == name], cut_off(run["method"], run["setting"], config)
        caught = (part["score"] >= limit).groupby(part["scenario"]).sum()
        swapped = part[~part["scenario"].isin([n for n in names if scenarios(config)[n][0] == "km"])]
        rounded_rows.append(
            {"run": name} | {n: int(caught[n]) for n in caught.index if n.startswith("km")}
            | {"genuine_months_flagged": int(caught[GENUINE]),
               "paired_f1": measure(run["method"], part[~part["scenario"].isin(extra)], run["setting"], config)["paired_f1"],
               "paired_f1_with_rounded_km": measure(run["method"], swapped, run["setting"], config)["paired_f1"]})
    pd.DataFrame(rounded_rows).to_csv(target / f"{prefix}km_rounded_{year}.csv", index=False)
    cause = everything[everything["run"].eq("B1_knn | chosen") & everything["scenario"].str.startswith("km")]
    cause.groupby(["scenario", "metric"]).size().rename("months").to_csv(target / f"{prefix}km_cause_{year}.csv")
    print(main_table.to_string())


if __name__ == "__main__":
    if "--dry-run" in sys.argv:  # 2024, into a folder of the caller's choice
        main("tuning", folder=Path(sys.argv[sys.argv.index("--dry-run") + 1]))
    else:
        main()
