"""Fill the result blocks of README.md from the files in results/tables/. No number is typed by hand."""

import re

import numpy as np
import pandas as pd

from experiments.figures import NAMES
from steps.pipeline import with_frozen_settings
from steps.s1_load import ROOT, list_months, load_config
from steps.s3_profile import load_profiles
from steps.s4_score import MAD_TO_STD, floor_for, mad, months_before

ALL_NAMES = NAMES | {"ours | start": "Ours, starting settings",
                     "ours | chosen, registry for columns only": "Ours, registry for columns only"}
EXAMPLE = ("2024-03", "null_passenger_count")


def read(name: str) -> pd.DataFrame:
    """One result table."""
    return pd.read_csv(ROOT / load_config()["paths"]["tables"] / f"{name}.csv")


def label(run: str) -> str:
    """Readable name of a run."""
    if run in ALL_NAMES:
        return ALL_NAMES[run]
    return f"{NAMES[run.replace('| start', '| chosen')]}, starting settings"


def markdown(rows: list[list], header: list[str]) -> str:
    """A Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def example_block() -> str:
    """The worked example, calculated step by step."""
    month, metric = EXAMPLE
    detector = with_frozen_settings(load_config())["detector"]
    past = load_profiles(list_months("2022-01", months_before(month, 1)))[metric]
    value = load_profiles([month])[metric].iloc[0]
    recent, window = past.iloc[-detector["k_level"]:], past.to_numpy()[-detector["k_spread"]:]
    center, floor = float(np.median(recent)), floor_for("ratio", 0, detector)
    spread = MAD_TO_STD * mad(window) + floor
    row = read("ours_2024_scores").query("month == @month and scenario == 'genuine' and k_spread == "
                                         "@detector['k_spread'] and floor_scale == @detector['floor_scale']").iloc[0]
    year_ago = past[months_before(month, 12)]
    values = ", ".join(f"{v:.2%}" for v in recent)
    return "\n".join([
        f"In {month}, **{value:.2%}** of trips had no passenger count.",
        "",
        f"1. **Recent months.** The last {detector['k_level']} months had {values}. The median, the middle value, is {center:.2%}.",
        f"2. **Usual movement.** Over the last {detector['k_spread']} months, the typical distance from the median (the MAD) was "
        f"{mad(window):.3%}. Multiplied by {MAD_TO_STD}, plus a small floor of {floor:.1%}, that gives {spread:.3%}.",
        f"3. **Rolling score.** ({value:.2%} - {center:.2%}) / {spread:.3%} = **{abs(value - center) / spread:.1f}**.",
        f"4. **Last year.** The same month one year earlier had {year_ago:.2%}, so last year does not explain the jump either.",
        f"5. **Decision.** The smaller of the two scores is **{row['score']:.1f}**. It is above {detector['tau_q']:g}, so the month gets "
        "**QUARANTINE**. The file was genuine, so this is a false alarm: a person would check it and release it."])


def main_block() -> str:
    """The main 2025 table."""
    table = read("main_comparison").merge(read("uncertainty_2025")[["run", "low", "high"]], on="run")
    rows = [[label(r["run"]), f"{r['paired_f1']:.3f}", f"{r['low']:.3f} to {r['high']:.3f}",
             f"{r['false_alarms']} of {r['genuine_months']}", f"{r['reviews']} of {r['genuine_months']}",
             f"{r['average_precision']:.3f}"] for r in table.to_dict(orient="records")]
    return markdown(rows, ["Method", "Paired F1", "95% range", "False alarms", "Reviews", "Average precision"])


def findings_block() -> str:
    """What the main table says, including where other methods are better."""
    main = read("main_comparison").set_index("run")
    sure = read("uncertainty_2025").set_index("run")
    ours = main.loc["ours | chosen"]
    chosen = [n for n in main.index if n.endswith("| chosen") and not n.startswith("ours")]
    lines = [f"- Our method has a paired F1 of {ours['paired_f1']:.3f}. Flagging everything would score {2 / 3:.3f}."]
    better = [n for n in main.index if main.loc[n, "paired_f1"] > ours["paired_f1"]]
    lines += [f"- **{label(n)}** has a higher paired F1 ({main.loc[n, 'paired_f1']:.3f})." for n in better]
    better = [n for n in main.index if main.loc[n, "average_precision"] > ours["average_precision"]]
    lines.append("- **Higher average precision than ours** (" + f"{ours['average_precision']:.3f}): "
                 + ", ".join(f"{label(n)} ({main.loc[n, 'average_precision']:.3f})" for n in better) + ".")
    unclear = [label(n) for n in chosen if sure.loc[n, "clear_difference"] == "no"]
    clear = [label(n) for n in chosen if sure.loc[n, "clear_difference"] == "yes"]
    lines.append(f"- The difference in paired F1 is **too small to be sure** against: {', '.join(unclear)}.")
    lines.append(f"- Ours is clearly better than: {', '.join(clear)}.")
    return "\n".join(lines)


def ablation_block() -> str:
    """The ablation table."""
    rows = [[r["variant"], f"{r['paired_f1']:.3f}", r["false_alarms"], r["alerts"], f"{r['average_precision']:.3f}"]
            for r in read("ablation").to_dict(orient="records")]
    return markdown(rows, ["Variant", "Paired F1", "False alarms", "Alerts (WARN or QUARANTINE)", "Average precision"])


def runtime_block() -> str:
    """The run times."""
    return markdown([[r["task"].replace("_", " "), f"{r['median_seconds']:.1f}"]
                     for r in read("runtime").to_dict(orient="records")], ["Task", "Seconds"])


BLOCKS = {"example": example_block, "main": main_block, "findings": findings_block,
          "ablation": ablation_block, "runtime": runtime_block}


def filled(text: str) -> str:
    """The README text with every block written again."""
    for name, make in BLOCKS.items():
        pattern = rf"(<!-- begin:{name} -->\n).*?(<!-- end:{name} -->)"
        text, count = re.subn(pattern, lambda m: m[1] + make() + "\n" + m[2], text, flags=re.S)
        if count != 1:
            raise ValueError(f"README.md needs exactly one block called {name}")
    return text


if __name__ == "__main__":
    path = ROOT / "README.md"
    path.write_text(filled(path.read_text()))
