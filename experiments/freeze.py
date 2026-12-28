"""Write frozen_settings.yaml from the 2024 choices. Refuses to replace an existing file.

`--add NAME` adds one new method and leaves everything already frozen as it is.
"""

import sys
from datetime import date

import yaml

from steps.s1_load import ROOT, load_config


HEADER = "# Do not edit. 2025 is scored with exactly these settings.\n"


def add_method(name: str) -> None:
    """Add the settings of a method that is not in the frozen file yet."""
    config = load_config()
    tables = ROOT / config["paths"]["tables"]
    target = tables / "frozen_settings.yaml"
    content = yaml.safe_load(target.read_text())
    if name in content["methods"]:
        raise ValueError(f"{name} is already frozen")
    chosen = yaml.safe_load((tables / "chosen_settings_2024.yaml").read_text())
    content["methods"][name] = {"added_on": date.today().isoformat(),
                                "start": config["experiments"]["methods"][name]["start"],
                                "chosen": chosen[name]}
    target.write_text(HEADER + yaml.safe_dump(content, sort_keys=False))


def main() -> None:
    config = load_config()
    tables = ROOT / config["paths"]["tables"]
    target = tables / "frozen_settings.yaml"
    if target.exists():
        raise FileExistsError("the settings are already frozen")
    chosen = yaml.safe_load((tables / "chosen_settings_2024.yaml").read_text())
    methods = {}
    for method, described in config["experiments"]["methods"].items():
        methods[method] = {"start": described["start"], "chosen": chosen[method]}
        if "old_rule" in described:
            methods[method]["old_rule"] = described["old_rule"]
    for setting in methods["ours"].values():
        setting["tau_w"] = setting["tau_q"] / 2
    fixed = {k: config["detector"][k] for k in ("k_level", "n_min", "floors", "history_policy")}
    content = {
        "frozen_on": date.today().isoformat(),
        "tuned_on": "2024-01 to 2024-12",
        "rule": f"within {config['experiments']['f1_margin']} of the best paired F1: fewest reviews, "
                "then fewer false alarms, then the higher threshold",
        "seed": config["seed"],
        "same_for_all_settings_of_ours": fixed,
        "methods": methods,
    }
    target.write_text(HEADER + yaml.safe_dump(content, sort_keys=False))
    print(target.read_text())


if __name__ == "__main__":
    add_method(sys.argv[2]) if sys.argv[1:2] == ["--add"] else main()
