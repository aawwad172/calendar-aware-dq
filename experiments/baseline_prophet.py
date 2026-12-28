"""B3, Prophet: forecast each metric from past months and compare with the forecast interval."""

import json
import logging
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

import numpy as np
import pandas as pd

from steps.s1_load import ROOT, list_months, load_config
from steps.s3_profile import load_profiles
from steps.s4_score import (MIN_PAST_VALUES, check_scoring_allowed, comparable_metrics, floor_for,
                            months_before)

INTERVAL = 0.95


def forecast(past: pd.Series, month: str, kind: str, seed: int) -> dict:
    """Fit on the past values of one metric and forecast one month."""
    from prophet import Prophet

    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    values = np.log(past) if kind == "count" else past
    model = Prophet(yearly_seasonality=3, weekly_seasonality=False, daily_seasonality=False,
                    interval_width=INTERVAL)
    data = pd.DataFrame({"ds": pd.to_datetime([f"{m}-01" for m in past.index]),
                         "y": values.to_numpy(float)})
    model.fit(data, seed=seed)
    np.random.seed(seed)  # the interval is found by random sampling
    row = model.predict(pd.DataFrame({"ds": [pd.Timestamp(f"{month}-01")]})).iloc[0]
    return {"forecast": float(row["yhat"]),
            "half_width": float(row["yhat_upper"] - row["yhat_lower"]) / 2}


def forecast_month(month: str, config: dict) -> dict[str, dict]:
    """Forecasts of every scored metric for one month. Computed once, then read from a file."""
    check_scoring_allowed(month, config)
    path = ROOT / config["paths"]["forecasts"] / f"{month}.json"
    if not path.exists():
        profiles = load_profiles(list_months(config["months"]["history"]["start"], month))
        history = profiles.loc[:months_before(month, 1)]
        metrics = comparable_metrics(profiles.loc[month].dropna(), month, history)
        result = {name: forecast(past, month, kind, config["seed"])
                  for name, (kind, _, past) in metrics.items() if len(past) >= MIN_PAST_VALUES}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        temporary.write_text(json.dumps(result, indent=1) + "\n")
        temporary.replace(path)
    return json.loads(path.read_text())


def score_prophet(profile: pd.Series, month: str, history: pd.DataFrame, forecasts: dict,
                  detector: dict, seed: int) -> tuple[float, str]:
    """Largest distance from the forecast, in half-widths of its interval, and the metric."""
    scores = {}
    for name, (kind, value, past) in comparable_metrics(profile, month, history).items():
        if np.isnan(value) or len(past) < MIN_PAST_VALUES:
            continue
        if name not in forecasts:  # a code that occurs only in a damaged copy
            forecasts[name] = forecast(past, month, kind, seed)
        expected = forecasts[name]
        value = np.log(value) if kind == "count" else value
        scores[name] = abs(value - expected["forecast"]) / (
            expected["half_width"] + floor_for(kind, expected["forecast"], detector))
    worst = max(scores, key=scores.get)
    return scores[worst], worst


def main() -> None:
    """Make the forecasts of every month that may be scored, several months at a time."""
    config = load_config()
    months = list_months(config["months"]["tuning"]["start"], config["months"]["last_scored_month"])
    print("Note: Prophet advises at least two years of data; January 2024 has exactly 24 months.")
    with ProcessPoolExecutor(config["experiments"]["prophet_workers"]) as pool:
        jobs = {pool.submit(partial(forecast_month, m, config)): m for m in months}
        for job in as_completed(jobs):
            print(f"{jobs[job]}: {len(job.result())} forecasts", flush=True)


if __name__ == "__main__":
    sys.exit(main())
