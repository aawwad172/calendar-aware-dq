"""Helpers of notebooks/demo.ipynb: big tables, big charts and short live steps.

Everything is calculated by functions of steps/ and experiments/, with the frozen settings, or
read from results/tables/. Nothing here writes a file.
"""

import io
import platform
import sys
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import mistune
import numpy as np
import pandas as pd
from IPython.display import HTML, Image
from jupyter_client.kernelspec import KernelSpecManager

from experiments.baseline_prophet import forecast_month
from experiments.corrupt import SCHEMA_CHANGES, WITH_INTENSITY, damaged_profile, load_original
from experiments.evaluate import GENUINE, cut_off, f1_by_scenario, score_one, split
from experiments.final_test import MAIN, load_frozen
from experiments.figures import NAMES
from experiments.readme_tables import findings_block, read
from steps.pipeline import with_frozen_settings
from steps.s1_load import ROOT, list_months, load_config, month_path
from steps.s2_schema import check_schema, column_families, load_registry
from steps.s3_profile import build_profile, load_profiles, profiles_table
from steps.s4_score import (MAD_TO_STD, comparable_metrics, floor_for, metric_info, metric_reference, months_before,
                            score_metric, score_month)
from steps.s5_decide import ACCEPT, QUARANTINE, WARN, decide
from steps.s6_report import format_value, reason

KERNEL = "taxi-dq"
CONFIG = with_frozen_settings(load_config())
MONTHS = [m for name in ("history", "tuning", "test")
          for m in list_months(CONFIG["months"][name]["start"], CONFIG["months"][name]["end"])]
COLORS = {ACCEPT: "#1a7f37", WARN: "#c75b00", QUARANTINE: "#c62828"}
INK, SOFT, LIGHT, BLUE = "#1a1a1a", "#666666", "#e6e6e6", "#1f6fd1"
STYLE = {"font.size": 17, "axes.titlesize": 22, "axes.titleweight": "bold", "axes.titlelocation": "left",
         "axes.titlepad": 16, "axes.labelsize": 17, "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#bbbbbb", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
         "ytick.color": INK, "figure.facecolor": "white", "axes.facecolor": "white"}
METHODS = {"ours": MAIN, "B0_rules": "B0_rules | chosen", "B1_knn": "B1_knn | chosen", "B1_yoy": "B1_yoy | chosen",
           "B2_avh_simplified": "B2_avh_simplified | chosen", "B3_prophet": "B3_prophet | chosen"}


# ---------- showing things ----------

def image(figure) -> Image:
    """A chart as a picture, so it looks the same in VS Code, Jupyter and the HTML copy."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    return Image(buffer.getvalue(), width=int(figure.get_figwidth() * 80))


def table(data: pd.DataFrame, title: str, bold_row: int | None = None, height: int | None = None) -> HTML:
    """A large table. Decisions are coloured. `height` in pixels makes a long table scroll."""
    def color(value) -> str:
        return f"background-color:{COLORS[value]};color:white;font-weight:bold" if value in COLORS else ""
    styled = data.style.hide(axis="index").map(color).set_table_styles([
        {"selector": "", "props": "border-collapse:collapse;background:white;color:#1a1a1a"},
        {"selector": "th", "props": "font-size:18px;text-align:left;padding:8px 16px;background:#eeeeee;"
                                    "color:#1a1a1a;position:sticky;top:0"},
        {"selector": "td", "props": "font-size:18px;text-align:left;padding:8px 16px;border-bottom:1px solid #dddddd"}])
    if bold_row is not None:
        styled = styled.set_properties(subset=(data.index[[bold_row]], slice(None)), **{"font-weight": "bold"})
    box = f"max-height:{height}px;overflow:auto" if height else "overflow-x:auto"
    return HTML(f"<div style='background:white;color:{INK};padding:10px'><div style='font-size:24px;font-weight:bold;"
                f"margin-bottom:10px'>{title}</div><div style='{box}'>{styled.to_html()}</div></div>")


def message(text: str, color: str = INK) -> HTML:
    """One large line of text."""
    return HTML(f"<div style='background:white;font-size:24px;line-height:1.5;padding:14px 18px;color:{INK};"
                f"border-left:10px solid {color}'>{text}</div>")


def banner(result: dict) -> HTML:
    """The decision of a month in its colour, with the reason in one sentence."""
    color = COLORS[result["decision"]]
    score = f"Score {result['score']:.2f}. " if result["schema"]["schema_ok"] else ""
    return message(f"<b>{result['month']}: <span style='color:{color}'>{result['decision']}</span></b><br>"
                   f"{score}{reason(result, CONFIG['detector'])}", color)


def label(metric: str) -> str:
    """Plain name of a metric, for a table or a title."""
    if metric == "columns":
        return "the list of columns"
    text = (metric_info(metric) or {}).get("label", metric.replace("_", " "))
    return text[0].upper() + text[1:]


def shown(value: float, metric: str) -> str:
    """A metric value in readable form."""
    return format_value(value, metric_info(metric)["kind"])


# ---------- 0 and 1: setup and overview ----------

def check_setup() -> None:
    """One line: is everything here that the demo needs?"""
    specs = KernelSpecManager().get_all_specs()
    spec = specs.get(KERNEL, {}).get("spec", {})
    right = bool(spec) and Path(spec["argv"][0]).parent == Path(sys.executable).parent
    kernel = spec["display_name"] if right else f"NOT {KERNEL}, but {sys.executable}"
    needed = ("main_comparison", "uncertainty_2025", "recall_by_corruption", "genuine_months_2025", "all_scores_2025",
              "flagged_genuine_2025", "ablation")
    folders = {k: ROOT / CONFIG["paths"][k] for k in ("profiles", "tables")}
    found = {"trip files": (sum(month_path(m).exists() for m in MONTHS), len(MONTHS)),
             "profiles": (sum((folders["profiles"] / f"{m}.json").exists() for m in MONTHS), len(MONTHS)),
             "result tables": (sum((folders["tables"] / f"{n}.csv").exists() for n in needed), len(needed))}
    ready = right and all(have == want for have, want in found.values())
    print(" | ".join(["READY" if ready else "NOT READY", f"Python {platform.python_version()}", f"kernel: {kernel}",
                      *(f"{name}: {have} of {want}" for name, (have, want) in found.items())]))


def diagram() -> Image:
    """The pipeline in six boxes."""
    steps = [("1. Load", "one file\nper month"), ("2. Check", "column names\nand types"),
             ("3. Profile", "one row of\nnumbers"), ("4. Score", "recent months\n+ last year"),
             ("5. Decide", "from the\nworst number")]
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(16, 4.2))
        for i, (name, text) in enumerate(steps):
            axis.add_patch(plt.Rectangle((i * 3, 0), 2.4, 2, facecolor="#e8f1fc", edgecolor=BLUE, lw=2))
            axis.text(i * 3 + 1.2, 1.5, name, ha="center", va="center", fontweight="bold", fontsize=17)
            axis.text(i * 3 + 1.2, 0.7, text, ha="center", va="center", fontsize=16)
            axis.annotate("", (i * 3 + 2.97, 1), (i * 3 + 2.43, 1), arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": SOFT})
        for i, name in enumerate(COLORS):
            axis.add_patch(plt.Rectangle((15, 1.45 - i * 0.75), 2.7, 0.6, color=COLORS[name]))
            axis.text(16.35, 1.75 - i * 0.75, name, ha="center", va="center", color="white", fontweight="bold")
        axis.annotate("", (10.2, -0.03), (13.2, -0.03), arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": SOFT,
                                                                  "connectionstyle": "arc3,rad=-0.35"})
        axis.text(11.7, -1.0, "accepted or reviewed months become history", ha="center", fontsize=16, color=SOFT)
        axis.set(xlim=(-0.1, 17.8), ylim=(-1.2, 2.3))
        axis.axis("off")
        return image(figure)


# ---------- 2 and 3: load and profile ----------

def files_table(counts: pd.DataFrame) -> HTML:
    """The trip files as a grid: one row per year, one column per month, in millions of trips."""
    months = counts["filename"].str.extract(r"(\d{4})-(\d{2})\.parquet$")
    grid = (counts["trips"] / 1e6).groupby([months[0], months[1]]).sum().unstack()
    grid = grid.map("{:.1f}".format).assign(Total=(counts["trips"] / 1e6).groupby(months[0]).sum().map("{:.1f}".format))
    grid = grid.rename_axis("Year").reset_index()
    return table(grid, f"{len(counts)} files, {counts['trips'].sum():,} trips (millions of trips per file)")


def rows_to_numbers(month: str, profile: dict, seconds: float) -> HTML:
    """How much smaller a month becomes."""
    history = load_profiles(list_months(MONTHS[0], months_before(month, 1)))
    scored = len(comparable_metrics(pd.Series(profile), month, history))
    return message(f"<b style='color:{BLUE}'>{profile['rows']:,.0f} rows</b> became <b style='color:{BLUE}'>one row</b> "
                   f"of {len(profile)} numbers in {seconds:.1f} seconds.<br>Our method scores {scored} numbers per month. "
                   "Most of the others are for the k-NN baseline.", BLUE)


def profile_table(profiles: pd.DataFrame, title: str) -> HTML:
    """A few columns of the profiles. Scrolls when it is long."""
    names = {"rows_per_day": "Trips per day", "null_passenger_count": "No passenger count", "negative_fare": "Negative fare",
             "zero_distance": "Zero distance", "night_share": "Night trips", "p50_trip_distance": "Median distance",
             "p50_fare_amount": "Median fare", "p95_fare_amount": "High fare (95%)"}
    data = pd.DataFrame({text: [shown(v, name) for v in profiles[name]] for name, text in names.items()})
    data.insert(0, "Month", list(profiles.index))
    return table(data, title, height=480 if len(data) > 12 else None)


# ---------- 4: one metric ----------

def one_metric(month: str, metric: str) -> dict:
    """Both comparisons of one metric, step by step."""
    detector, kind = CONFIG["detector"], metric_info(metric)["kind"]
    values = load_profiles(list_months(MONTHS[0], month))[metric]
    past = values.iloc[:-1]
    reference = metric_reference(month, past, kind, detector)
    return {"month": month, "metric": metric, "kind": kind, "values": values, "reference": reference,
            "score": score_metric(values.iloc[-1], month, past, kind, detector, reference)}


def one_metric_chart(found: dict) -> Image:
    """The last 13 months, with the months that both comparisons use."""
    month, values = found["month"], found["values"].iloc[-13:]
    k_level = CONFIG["detector"]["k_level"]
    colors = [SOFT] * len(values)
    colors[-1], colors[0] = INK, "#7a3db8"
    colors[-1 - k_level:-1] = [BLUE] * k_level
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(15, 5.5))
        axis.plot(range(len(values)), values, color="#cccccc", lw=2, zorder=1)
        axis.scatter(range(len(values)), values, s=[90 if c == SOFT else 300 for c in colors], color=colors, zorder=2)
        for position, text in ((0, "last year"), (len(values) - 1 - k_level // 2 - 1, f"last {k_level} months"),
                               (len(values) - 1, "this month")):
            axis.annotate(text, (position, values.iloc[position]), xytext=(12, 12), textcoords="offset points",
                          ha="left", fontweight="bold", color=colors[position])
        axis.set_xticks(range(len(values)), values.index, rotation=45, ha="right")
        axis.margins(y=0.22)
        axis.set_xlim(-0.6, len(values) + 0.5)
        axis.set_title(f"{label(found['metric'])}: {month} against its history")
        return image(figure)


def one_metric_table(found: dict) -> HTML:
    """Expected value, MAD, spread and score of both comparisons."""
    detector, reference, score = CONFIG["detector"], found["reference"], found["score"]
    columns = {}
    for name, center, spread, z in (("Recent months", reference["center"], reference["spread_r"], score["z_r"]),
                                    ("Same month last year", reference["expected"], reference["spread_s"], score["z_s"])):
        floor = floor_for(found["kind"], center, detector)
        columns[name] = [f"{score['value']:.3f}", f"{center:.3f}", f"{spread / MAD_TO_STD:.4f}",
                         f"{spread + floor:.4f}", f"{abs(score['value'] - center):.3f}", f"{z:.2f}"]
    steps = ["Observed value", f"Expected value (median of {detector['k_level']} months; last year is adjusted)",
             f"MAD of the last {detector['k_spread']} months (last year: of past errors)",
             f"Usual movement = {MAD_TO_STD} x MAD + small floor", "Distance from expected", "Score = distance / usual movement"]
    data = pd.DataFrame({"Step": steps} | columns)
    return table(data, f"{label(found['metric'])}, {found['month']}", bold_row=len(steps) - 1)


def smaller_score(found: dict) -> HTML:
    """The rule of our method, applied to this metric."""
    score, detector = found["score"], CONFIG["detector"]
    alone = "would give a warning" if score["z_r"] >= detector["tau_w"] else "would not give a warning"
    both = "gives a warning" if score["c"] >= detector["tau_w"] else "gives no warning"
    return message(f"We keep the smaller score: min({score['z_r']:.2f}, {score['z_s']:.2f}) = <b>{score['c']:.2f}</b>.<br>"
                   f"Warning starts at {detector['tau_w']:g}. Recent months alone {alone}. Together with last year, it {both}.", BLUE)


# ---------- 5 and 6: decide, then break the data ----------

def judge(month: str, columns: dict, profile: dict) -> dict:
    """Check the columns, score and decide one version of a month, as the pipeline does."""
    registry = load_registry()
    history = load_profiles(list_months(MONTHS[0], months_before(month, 1)))
    result = score_month(pd.Series(profile), month, history, registry, CONFIG)
    result["schema"] = check_schema(columns, month, registry)
    result["decision"] = decide(result["schema"]["schema_ok"], result["score"], result["metrics"], CONFIG["detector"])
    return result | {"columns": columns, "profile": profile}


def judge_file(month: str) -> dict:
    """Judge the real file of a month, profiled now."""
    with duckdb.connect() as con:
        return judge(month, column_families(month_path(month), con), build_profile(month_path(month), month, con))


def top_metrics(result: dict, count: int = 5) -> HTML:
    """The metrics with the highest scores."""
    rows = result["metrics"].head(count)
    data = pd.DataFrame({
        "Metric": [label(n) for n in rows.index], "Observed": [shown(r["value"], n) for n, r in rows.iterrows()],
        "Recent months suggest": [shown(r["expected_rolling"], n) for n, r in rows.iterrows()],
        "Last year suggests": [shown(r["expected_seasonal"], n) for n, r in rows.iterrows()],
        "Score": rows["c"].map("{:.2f}".format)})
    limits = CONFIG["detector"]
    return table(data, f"The {count} highest scores (WARN from {limits['tau_w']:g}, QUARANTINE from {limits['tau_q']:g})", bold_row=0)


def damage(month: str, error: str, level: float) -> dict:
    """Damage a copy of the month in memory, then judge the copy. The file is only read."""
    if error not in (*WITH_INTENSITY, *SCHEMA_CHANGES):
        raise ValueError(f"ERROR must be one of: {', '.join([*WITH_INTENSITY, *SCHEMA_CHANGES])}")
    if not 0 < level <= 1:
        raise ValueError("LEVEL must be above 0 and at most 1, for example 0.10")
    share = None if error in SCHEMA_CHANGES else level
    with duckdb.connect() as con:
        load_original(month_path(month), con)
        copy = damaged_profile(error, share, month, CONFIG["seed"], con)
    name = error if share is None else f"{error} {level:.0%}"
    return judge(month, copy["columns"], copy["profile"]) | {"damage": name}


def before_after(before: dict, after: dict) -> HTML:
    """The same month before and after the damage."""
    worst = after["worst_metric"] if after["schema"]["schema_ok"] else before["worst_metric"]
    row = {"Version": [], "Decision": [], "Month score": [], "Worst metric": [], label(worst): []}
    for name, result in (("Before (real file)", before), (f"After: {after['damage']}", after)):
        ok = result["schema"]["schema_ok"]
        value = result["profile"].get(worst)
        for key, cell in zip(row, (name, result["decision"], f"{result['score']:.2f}" if ok else "columns are wrong",
                                   label(result["worst_metric"] if ok else "columns"),
                                   "n/a" if value is None else shown(value, worst))):
            row[key].append(cell)
    return table(pd.DataFrame(row), f"{before['month']} before and after")


def more_examples(month: str, examples: list[tuple[str, float, str]]) -> HTML:
    """Damage the month in several ways and compare each result with what we expected."""
    rows = []
    for error, level, expected in examples:
        result = damage(month, error, level)
        found = "caught" if result["decision"] == QUARANTINE else "missed"
        rows.append({"Damage": result["damage"], "Decision": result["decision"], "Month score": f"{result['score']:.2f}",
                     "Worst metric": label(result["worst_metric"]), "We expected": expected, "Result": found,
                     "As expected?": "yes" if found == expected else "NO"})
    return table(pd.DataFrame(rows), f"Two more kinds of damage, {month}")


# ---------- 7: baselines ----------

def all_methods(result: dict) -> HTML:
    """Give one version of a month to every method, with the frozen settings."""
    month, frozen, config = result["month"], load_frozen(CONFIG), load_config()
    history = load_profiles(list_months(MONTHS[0], months_before(month, 1)))
    rows = []
    for method, run in METHODS.items():
        setting = frozen[method]["chosen"]
        store = dict(forecast_month(month, config)) if method == "B3_prophet" else {}
        found = score_one(method, result["columns"], pd.Series(result["profile"]), month, history, setting, config, store)
        limit = cut_off(method, setting, config)
        decision = result["decision"] if method == "ours" else QUARANTINE if found["score"] >= limit else ACCEPT
        rows.append({"Method": NAMES[run], "Score": f"{found['score']:.3f}", "Threshold": f"{limit:g}",
                     "Decision": decision, "Metric with the highest score": label(found["metric"])})
    return table(pd.DataFrame(rows), f"{month}, {result.get('damage', 'no damage')}: every method", bold_row=0)


# ---------- 8: registry ----------

def registry_january() -> HTML:
    """January 2025 with and without the registry, from the saved results."""
    saved = read("genuine_months_2025").query("month == '2025-01'").set_index("run")
    data = pd.DataFrame([{"Version": text, "Decision": saved.loc[run, "decision"],
                          "Score": "columns are wrong" if np.isinf(saved.loc[run, "score"]) else f"{saved.loc[run, 'score']:.2f}",
                          "Reason": "an unknown new column" if saved.loc[run, "metric"] == "columns" else label(saved.loc[run, "metric"])}
                         for text, run in (("With registry", MAIN), ("Without registry", "ours | chosen, no registry"))])
    return table(data, "January 2025, a real file")


def registry_year() -> Image:
    """All months of 2025 with and without the registry."""
    saved = read("genuine_months_2025").pivot(index="run", columns="month", values="decision")
    rows = {"With registry": saved.loc[MAIN], "Without registry": saved.loc["ours | chosen, no registry"]}
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(16, 3.4))
        for y, decisions in enumerate(rows.values()):
            for x, decision in enumerate(decisions):
                axis.add_patch(plt.Rectangle((x - 0.47, y - 0.44), 0.94, 0.88, color=COLORS[decision]))
                axis.text(x, y, {QUARANTINE: "Quaran-\ntine"}.get(decision, decision.capitalize()), ha="center", va="center",
                          color="white", fontsize=15, fontweight="bold")
        axis.set(xlim=(-0.5, len(saved.columns) - 0.5), ylim=(1.5, -0.5))
        axis.set_yticks(range(2), list(rows))
        axis.set_xticks(range(len(saved.columns)), saved.columns)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title("Decisions on the real files of 2025")
        return image(figure)


# ---------- 9: how we measured ----------

def example_counts(scenario: str) -> dict:
    """Precision, recall and F1 of our method for one kind of damage, from the saved 2025 scores."""
    saved = read("all_scores_2025").query("run == @MAIN and scenario in [@GENUINE, @scenario]")
    limit = CONFIG["detector"]["tau_q"]
    genuine, damaged = (part.set_index("month")["score"] >= limit for part in split(saved))
    caught, alarms = int(damaged.sum()), int(genuine.sum())
    return {"scenario": scenario, "genuine": genuine, "damaged": damaged, "caught": caught, "alarms": alarms,
            "precision": caught / (caught + alarms), "recall": caught / len(damaged),
            "f1": float(f1_by_scenario(saved, limit)[scenario])}


def example_chart(found: dict) -> Image:
    """24 squares: 12 real months and their 12 damaged copies, flagged or not."""
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(16, 3.6))
        for y, name in enumerate(("genuine", "damaged")):
            for x, flagged in enumerate(found[name]):
                axis.add_patch(plt.Rectangle((x - 0.45, y - 0.42), 0.9, 0.84, facecolor=COLORS[QUARANTINE] if flagged else LIGHT))
                axis.text(x, y, "flagged" if flagged else "passed", ha="center", va="center",
                          color="white" if flagged else INK, fontsize=14)
        axis.set(xlim=(-0.5, len(found["genuine"]) - 0.5), ylim=(1.5, -0.5))
        axis.set_yticks(range(2), ["Real months", f"Damaged: {found['scenario'].replace('_', ' ')}%"])
        axis.set_xticks(range(len(found["genuine"])), found["genuine"].index)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title("Red on top is a false alarm. Grey below is a miss.")
        return image(figure)


def example_table(found: dict) -> HTML:
    """The three measures with their sums."""
    caught, alarms, total = found["caught"], found["alarms"], len(found["damaged"])
    data = pd.DataFrame({
        "Measure": ["Precision", "Recall", "F1"],
        "Question": ["Of the flagged months, how many were damaged?", "Of the damaged months, how many did we flag?",
                     "Both in one number"],
        "Calculation": [f"{caught} / ({caught} + {alarms})", f"{caught} / {total}",
                        f"2 x {caught} / (2 x {caught} + {alarms} + {total - caught})"],
        "Result": [f"{found[k]:.3f}" for k in ("precision", "recall", "f1")]})
    return table(data, "One worked example from our 2025 results", bold_row=2)


def paired_f1_note() -> HTML:
    """From one F1 to the paired F1, and the score of flagging everything."""
    saved = read("all_scores_2025").query("run == @MAIN and not scenario.str.startswith('km_rounded')")
    each = f1_by_scenario(saved, CONFIG["detector"]["tau_q"])
    everything = f1_by_scenario(saved, -np.inf).mean()
    return message(f"We repeat this for all {len(each)} kinds of damage. The average is the <b>paired F1: {each.mean():.3f}</b>."
                   f"<br>A lazy method that flags every month gets {everything:.3f}. A useful method must beat that.", BLUE)


# ---------- 10: results ----------

def main_table() -> HTML:
    """The main 2025 results, with settings chosen on 2024."""
    data = read("main_comparison").merge(read("uncertainty_2025")[["run", "low", "high"]], on="run").set_index("run").loc[list(NAMES)]
    total = data["genuine_months"].iloc[0]
    rows = pd.DataFrame({"Method": list(NAMES.values()), "Paired F1": data["paired_f1"].map("{:.3f}".format),
                         "95% range": [f"{a:.3f} to {b:.3f}" for a, b in zip(data["low"], data["high"])],
                         f"False alarms (of {total})": data["false_alarms"], f"Reviews (of {total})": data["reviews"],
                         "Average precision": data["average_precision"].map("{:.3f}".format)}).reset_index(drop=True)
    return table(rows, "Results on the test year 2025", bold_row=0)


def dots(names: list[str], values, title: str, low=None, high=None, line: float | None = None) -> Image:
    """One dot per row, ours in blue, with optional 95% ranges and a dashed reference line."""
    rows, colors = np.arange(len(names))[::-1], [BLUE] + [SOFT] * (len(names) - 1)
    ends = values if high is None else high
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(15, 1.6 + 0.62 * len(names)))
        if line is not None:
            axis.axvline(line, color=INK, ls="--", lw=1.5)
            axis.text(line, len(names) - 0.3, "flag everything", ha="center", va="center", fontsize=15,
                      bbox={"facecolor": "white", "edgecolor": "none"})
        if low is not None:
            axis.hlines(rows, low, high, color=colors, lw=5, alpha=0.45)
        axis.scatter(values, rows, s=220, color=colors, zorder=3)
        for row, value, end in zip(rows, values, ends):
            axis.annotate(f"{value:.3f}", (end, row), xytext=(16, 0), textcoords="offset points", va="center",
                          fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        axis.set_yticks(rows, names)
        axis.set_ylim(-0.6, len(names))
        axis.margins(x=0.1)
        axis.grid(axis="x", color=LIGHT)
        axis.set_xlabel("Paired F1 (higher is better)")
        axis.set_title(title, pad=24)
        return image(figure)


def f1_chart() -> Image:
    """Paired F1 of every method with its 95% range."""
    data = read("uncertainty_2025").set_index("run").loc[list(NAMES)]
    return dots(list(NAMES.values()), data["paired_f1"], "Paired F1 on 2025. The bar is the 95% range.", data["low"],
                data["high"], 2 / 3)


def recall_chart() -> Image:
    """Damaged months caught, by error, level and method. The last row has no damage."""
    recall = read("recall_by_corruption").dropna(subset="share_of_rows")
    alarms = read("main_comparison").set_index("run")["false_alarms"]
    runs, errors = list(METHODS.values()), list(dict.fromkeys(recall["error"]))
    short = ["Ours", "Rules", "k-NN", "B1-yoy", "AVH", "Prophet"]
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(19, 9), sharey=True, gridspec_kw={"wspace": 0.05})
        for axis, (level, part) in zip(axes, recall.groupby("share_of_rows")):
            grid = part.pivot(index="error", columns="run", values="caught").loc[errors, runs].to_numpy()
            for y, row in enumerate([*grid, alarms[runs]]):
                y += 0.5 * (y == len(errors))
                for x, value in enumerate(row):
                    strength = value / part["copies"].iloc[0]
                    axis.add_patch(plt.Rectangle((x - 0.47, y - 0.45), 0.94, 0.9, color=plt.cm.Blues(0.05 + 0.75 * strength)))
                    axis.text(x, y, value, ha="center", va="center", color="white" if strength > 0.6 else INK, fontsize=17)
            axis.set(xlim=(-0.5, len(runs) - 0.5), ylim=(len(errors) + 1.05, -0.6))
            axis.set_xticks(range(len(runs)), short, rotation=35, ha="left", fontsize=15)
            axis.xaxis.tick_top()
            axis.set_yticks([*range(len(errors)), len(errors) + 0.5], [*(e.replace("_", " ") for e in errors), "NO DAMAGE"])
            axis.tick_params(length=0)
            axis.spines[:].set_visible(False)
            axis.set_title(f"{level:.0%} damaged", loc="center")
        figure.suptitle(f"Months flagged, of {part['copies'].iloc[0]}. Compare each column with its last row.",
                        fontsize=23, fontweight="bold", y=1.1)
        return image(figure)


def ablation_chart() -> Image:
    """Paired F1 when one part of our method changes."""
    data = read("ablation")
    names = [f"{v} ({a} false alarms)" for v, a in zip(data["variant"], data["false_alarms"])]
    return dots(names, data["paired_f1"], "Change one part of our method at a time (2025)", line=2 / 3)


# ---------- 11: what we learned ----------

def findings() -> HTML:
    """Where we win, tie and lose, in the words of the README."""
    return message(mistune.html(findings_block()), BLUE)


def what_we_miss() -> HTML:
    """Damage that our method misses in most months that it does not flag anyway."""
    recall = read("recall_by_corruption").query("run == @MAIN")
    rows = recall[recall["recall_other_months"] < 0.5]
    data = pd.DataFrame({"Damage": rows["error"].str.replace("_", " "), "Level": rows["share_of_rows"].map("{:.0%}".format),
                         "Caught": [f"{a:.0f} of {b:.0f}" for a, b in zip(rows["caught_other_months"], rows["other_months"])]})
    return table(data.reset_index(drop=True), "What we miss (only months that pass when they are not damaged)")


def false_alarm(month: str = "2025-12") -> dict:
    """One saved false alarm of our method."""
    return read("flagged_genuine_2025").query("run == @MAIN and month == @month").iloc[0].to_dict()


def false_alarm_chart(alarm: dict) -> Image:
    """The metric behind a false alarm over two years."""
    month, metric = alarm["month"], alarm["metric"]
    values = load_profiles(list_months(months_before(month, 23), month))[metric] * 100
    colors = [COLORS[QUARANTINE] if m == month else "#9bbfe8" for m in values.index]
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(16, 5.5))
        axis.bar(range(len(values)), values, color=colors)
        axis.text(len(values) - 1.4, values.iloc[-1] + 0.15, f"{values.iloc[-1]:.1f}%", ha="left", fontweight="bold",
                  color=COLORS[QUARANTINE])
        axis.set_xlim(-0.8, len(values) + 0.6)
        axis.set_xticks(range(len(values)), values.index, rotation=60, ha="right")
        axis.set_ylabel("% of trips")
        axis.set_title(f"{label(metric)}: {month} is a real file, and we quarantined it")
        return image(figure)


def false_alarm_text(alarm: dict) -> HTML:
    """The same false alarm in words."""
    recent, year = (float(part.split()[-1]) for part in alarm["compared_with"].split(", "))
    return message(f"{alarm['month']}: {label(alarm['metric']).lower()} were <b>{alarm['observed']:.1%}</b>. Recent months suggest "
                   f"{recent:.1%} and last year suggests {year:.1%}. Score {alarm['score']:.1f}, limit {alarm['threshold']:g}.<br>"
                   "The method sees a real change, but it cannot know if the change is good or bad. A person must decide.",
                   COLORS[QUARANTINE])
