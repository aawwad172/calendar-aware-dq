"""The four figures of the paper, as PDF and PNG. They read only files in results/tables/.

Made for a narrow paper column. Shapes and numbers carry the meaning, so they work in greyscale.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap

from experiments.corrupt import scenarios
from steps.s1_load import ROOT, load_config

WIDTH = 3.5  # inches, one paper column
INK, SOFT, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
STYLE = {"font.size": 7, "font.family": "sans-serif", "axes.edgecolor": AXIS, "axes.labelcolor": SOFT,
         "xtick.color": SOFT, "ytick.color": INK, "text.color": INK, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0, "axes.spines.top": False,
         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "figure.dpi": 100}
NAMES = {"ours | chosen": "Ours", "ours | chosen, no registry": "Ours, no registry",
         "ours | old rule": "Ours, old rule", "B0_rules | chosen": "B0 static rules",
         "B1_knn | chosen": "B1 k-NN", "B1_yoy | chosen": "B1-yoy (extra)",
         "B2_avh_simplified | chosen": "B2 AVH (simplified)", "B3_prophet | chosen": "B3 Prophet"}


def tables() -> Path:
    """Where the result tables are."""
    return ROOT / load_config()["paths"]["tables"]


def save(figure, name: str) -> None:
    """Save as PDF for the paper and PNG for the screen."""
    folder = ROOT / load_config()["paths"]["figures"]
    figure.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(folder / f"{name}.png", dpi=300)
    plt.close(figure)


def scores_over_time() -> None:
    """Figure 1: our month score in 2024 and 2025, with thresholds, decisions and event months."""
    first = pd.read_csv(tables() / "genuine_months_2024.csv").query("method == 'ours' and settings == 'chosen'")
    second = pd.read_csv(tables() / "genuine_months_2025.csv").query("run == 'ours | chosen'")
    data = pd.concat([first, second])[["month", "decision", "score"]].reset_index(drop=True)
    events = set(yaml.safe_load((ROOT / "events.yaml").read_text())["months"])
    tau_q = second["threshold"].iloc[0]
    figure, axis = plt.subplots(figsize=(WIDTH, 2.3))
    for position, month in enumerate(data["month"]):
        if month in events:
            axis.axvspan(position - 0.5, position + 0.5, color="#ededed", lw=0, zorder=0)
    axis.plot(data.index, data["score"], color=AXIS, lw=1, zorder=1)
    for decision, marker, face in (("ACCEPT", "o", "white"), ("WARN", "^", "#9dc8f7"), ("QUARANTINE", "s", "#0e3d7e")):
        part = data[data["decision"] == decision]
        axis.scatter(part.index, part["score"], marker=marker, s=22, facecolor=face, edgecolor="#0e3d7e",
                     linewidth=0.8, zorder=3, label=decision.capitalize())
    for value, style, text in ((tau_q, "-", "quarantine"), (tau_q / 2, "--", "warn")):
        axis.axhline(value, color=SOFT, lw=0.8, ls=style, zorder=2)
        axis.text(len(data) - 0.3, value, f" {text}\n {value:g}", va="center", color=SOFT, fontsize=6)
    axis.axvline(11.5, color=AXIS, lw=0.6)
    axis.set_yscale("log")
    ticks = [t for t in (0.5, 1, 2, 4, 8, 16, 32, 64) if data["score"].min() * 0.7 <= t <= data["score"].max() * 1.4]
    axis.set_yticks(ticks, [f"{t:g}" for t in ticks])
    axis.minorticks_off()
    axis.set_xticks(range(0, len(data), 3), [data["month"][i][2:] for i in range(0, len(data), 3)])
    axis.set_xlim(-0.7, len(data) - 0.3)
    axis.set_ylabel("Month score (log scale)")
    handles, labels = axis.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#ededed"))
    axis.legend(handles, [*labels, "Event month"], ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                frameon=False, handletextpad=0.3, columnspacing=1)
    save(figure, "fig1_scores_over_time")


def two_panels(names: list[str], values, low, high, counts, total: int, count_title: str, file: str,
               highlight: int, xlabel: str = "Paired F1") -> None:
    """Left: a dot per row, with an optional 95% range. Right: a bar with a count."""
    rows = np.arange(len(names))[::-1]
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 0.55 + 0.22 * len(names)), sharey=True,
                                         gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.16})
    colors = [BLUE if i == highlight else SOFT for i in range(len(names))]
    if low is not None:
        left.hlines(rows, low, high, color=colors, lw=1.4)
    left.scatter(values, rows, s=24, color=colors, marker="o", zorder=3, edgecolor="white", linewidth=0.6)
    right_edge = np.asarray(high if high is not None else values)
    for row, value, edge in zip(rows, values, right_edge):
        left.text(edge + 0.012, row, f"{value:.3f}", va="center", fontsize=6.5)
    smallest = np.min(low if low is not None else values)
    left.set_xlim(smallest - 0.03, right_edge.max() + 0.1)
    left.set_yticks(rows, names)
    left.set_xlabel(xlabel)
    left.grid(axis="x", color=GRID, lw=0.5)
    left.set_axisbelow(True)
    right.barh(rows, counts, height=0.55, color=colors)
    for row, count in zip(rows, counts):
        right.text(count + 0.3, row, f"{count:g}", va="center", fontsize=6.5)
    right.set_xlim(0, total + 1.5)
    right.set_xticks([0, total // 2, total])
    right.set_xlabel(count_title)
    save(figure, file)


def methods() -> None:
    """Figure 2: paired F1 with its 95% range, and false alarms, per method."""
    table = pd.read_csv(tables() / "uncertainty_2025.csv").set_index("run").loc[list(NAMES)]
    alarms = pd.read_csv(tables() / "main_comparison.csv").set_index("run").loc[list(NAMES)]
    two_panels(list(NAMES.values()), table["paired_f1"], table["low"], table["high"],
               alarms["false_alarms"], int(alarms["genuine_months"].iloc[0]), "False alarms\n(of 12 months)",
               "fig2_methods", 0, "Paired F1, 2025 (line: 95% range)")


def recall_heatmap() -> None:
    """Figure 3: copies caught out of 12, by error, intensity and method."""
    recall = pd.read_csv(tables() / "recall_by_corruption.csv")
    shown = [n for n in NAMES if n not in ("ours | chosen, no registry", "ours | old rule")]
    wide = recall.pivot(index="scenario", columns="run", values="caught")[shown]
    listed = scenarios(load_config())
    wide = wide.loc[list(listed)]
    alarms = pd.read_csv(tables() / "main_comparison.csv").set_index("run").loc[shown, "false_alarms"]
    grid = np.vstack([wide.to_numpy(), alarms.to_numpy()])
    labels = [e if s is None else f"{e} {s:.0%}" for e, s in listed.values()] + ["no damage (false alarms)"]
    positions = [i + 0.6 * (i == len(grid) - 1) for i in range(len(grid))]
    figure, axis = plt.subplots(figsize=(WIDTH, 5.6))
    for row, y in enumerate(positions):
        for column, value in enumerate(grid[row]):
            axis.add_patch(plt.Rectangle((column - 0.48, y - 0.46), 0.96, 0.92, color=BLUES(value / 12), lw=0))
            axis.text(column, y, f"{value:g}", ha="center", va="center", fontsize=6,
                      color="white" if value >= 7 else INK)
    axis.set_xlim(-0.5, len(shown) - 0.5)
    axis.set_ylim(positions[-1] + 0.6, -0.6)
    axis.set_yticks(positions, labels, fontsize=6)
    axis.set_xticks(range(len(shown)), [NAMES[n].replace(" (", "\n(").replace("B0 static", "B0\nstatic")
                                        .replace("B3 ", "B3\n").replace("B2 ", "B2\n") for n in shown], fontsize=6)
    axis.xaxis.tick_top()
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xlabel("Copies flagged, of 12 months in 2025")
    save(figure, "fig3_recall")


def ablation() -> None:
    """Figure 4: paired F1 and alerts when one part of our method changes."""
    table = pd.read_csv(tables() / "ablation.csv")
    two_panels([v[0].upper() + v[1:] if not v.startswith("k_") else v for v in table["variant"]], table["paired_f1"], None, None, table["alerts"],
               int(table["genuine_months"].iloc[0]), "Alerts on good\nmonths (of 12)", "fig4_ablation", 0,
               "Paired F1, 2025")


def main() -> None:
    plt.rcParams.update(STYLE)
    scores_over_time()
    methods()
    recall_heatmap()
    ablation()


if __name__ == "__main__":
    main()
