"""The settings files load and agree with each other."""

import re

import yaml

from steps.s1_load import ROOT, load_config


def read(name: str):
    return yaml.safe_load((ROOT / name).read_text())


def test_warn_threshold_is_half_of_quarantine():
    detector = load_config()["detector"]
    assert detector["tau_w"] == detector["tau_q"] / 2


def test_registry_metrics_are_known():
    known = read("metrics.yaml")
    for entry in read("registry.yaml"):
        for metric in entry["metrics"]:
            assert metric in known["metrics"] or metric.startswith(tuple(known["prefixes"]))


def test_months_are_text_in_year_month_form():
    months = read("events.yaml")["months"]
    months += [e[k] for e in read("registry.yaml") for k in ("start_month", "end_month")]
    assert all(re.fullmatch(r"\d{4}-\d{2}", m) for m in months)


def test_detector_never_reads_event_labels():
    for path in (ROOT / "steps").glob("*.py"):
        assert "events.yaml" not in path.read_text(), path.name
