"""Step 6: write a JSON file and a short Markdown file for each month."""

import json
import math

from steps.s1_load import ROOT
from steps.s4_score import metric_info

TOP = 10


def format_value(value: float | None, kind: str) -> str:
    """Readable number: shares as percentages, counts with commas."""
    if value is None or math.isnan(value):
        return "n/a"
    if kind == "ratio":
        return f"{value:.3%}"
    return f"{value:,.0f}" if kind == "count" else f"{value:,.2f}"


def reason(result: dict, detector: dict) -> str:
    """One plain sentence that explains the decision."""
    schema, metrics = result["schema"], result["metrics"]
    if not schema["schema_ok"]:
        problems = [f"{kind} column(s): {', '.join(schema[kind])}"
                    for kind in ("missing", "extra", "changed") if schema[kind]]
        return f"The columns are not as expected ({'; '.join(problems)})."
    if result["decision"] == "ACCEPT":
        return "Every number is close to recent months or to the same month last year."
    # The month's worst metric, unless only a metric covered by the registry is unusual
    name = result["worst_metric"]
    if name is None or metrics.loc[name, "c"] < detector["tau_w"]:
        name = metrics.index[0]
    row = metrics.loc[name]
    kind = row["kind"]
    label = metric_info(name)["label"]
    subject = f"The share of {label}" if kind == "ratio" else f"The value of '{label}'"
    text = f"{subject} is {format_value(row['value'], kind)}, while recent months suggest " \
           f"{format_value(row['expected_rolling'], kind)}"
    if not math.isnan(row["z_s"]):
        text += f" and last year suggests {format_value(row['expected_seasonal'], kind)}"
    if isinstance(row["registry"], str):
        text += f"; this is a known change ({row['registry']})"
    return text + "."


def _clean(value):
    """Turn NaN into None, because JSON has no NaN."""
    return None if isinstance(value, float) and math.isnan(value) else value


def report_data(result: dict, detector: dict) -> dict:
    """The content of the JSON report."""
    metrics = result["metrics"]
    top = metrics[metrics["status"] == "scored"].head(TOP)
    unscored = metrics[metrics["status"] != "scored"]
    return {
        "month": result["month"],
        "decision": result["decision"],
        "month_score": _clean(result["score"]),
        "worst_metric": result["worst_metric"],
        "reason": reason(result, detector),
        "thresholds": {"warn": detector["tau_w"], "quarantine": detector["tau_q"]},
        "needed_review": result["needed_review"],
        "entered_history": result["entered_history"],
        "schema": result["schema"],
        "top_metrics": [{"metric": name} | {k: _clean(v) for k, v in row.items()}
                        for name, row in top.to_dict(orient="index").items()],
        "not_scored": unscored["status"].to_dict(),
        "seasonal_unavailable": list(metrics.index[metrics["seasonal"] == "seasonal_unavailable"]),
    }


def report_markdown(data: dict) -> str:
    """The Markdown version of the same report."""
    score = "n/a" if data["month_score"] is None else f"{data['month_score']:.2f}"
    limits = data["thresholds"]
    lines = [
        f"# {data['month']}: {data['decision']}",
        "",
        data["reason"],
        "",
        f"- Month score: {score} (warn from {limits['warn']}, quarantine from {limits['quarantine']})",
        f"- Columns: {'as expected' if data['schema']['schema_ok'] else 'NOT as expected'}",
        f"- Needed a review: {'yes' if data['needed_review'] else 'no'}",
        f"- Entered the history: {'yes' if data['entered_history'] else 'no'}",
    ]
    if data["schema"]["empty"]:
        lines.append(f"- Completely empty columns: {', '.join(data['schema']['empty'])}")
    if data["not_scored"]:
        listed = ", ".join(f"{name} ({why})" for name, why in data["not_scored"].items())
        lines.append(f"- Not scored: {listed}")
    if data["seasonal_unavailable"]:
        lines.append(f"- No comparison with last year: {', '.join(data['seasonal_unavailable'])}")
    lines += [
        "",
        f"## The {len(data['top_metrics'])} highest scores",
        "",
        "| Metric | Observed | Recent months suggest | Last year suggests | z_R | z_S | c | Known change |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in data["top_metrics"]:
        z_s = "n/a" if row["z_s"] is None else f"{row['z_s']:.2f}"
        values = [format_value(row[k], row["kind"])
                  for k in ("value", "expected_rolling", "expected_seasonal")]
        lines.append(f"| {row['metric']} | {' | '.join(values)} | {row['z_r']:.2f} | {z_s} "
                     f"| {row['c']:.2f} | {row['registry'] or ''} |")
    return "\n".join(lines) + "\n"


def write_report(result: dict, config: dict) -> None:
    """Write results/reports/<month>.json and .md."""
    folder = ROOT / config["paths"]["reports"]
    data = report_data(result, config["detector"])
    (folder / f"{result['month']}.json").write_text(json.dumps(data, indent=1) + "\n")
    (folder / f"{result['month']}.md").write_text(report_markdown(data))
