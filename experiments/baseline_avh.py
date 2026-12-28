"""B2, AVH-lite: a simplified version of Auto-Validate-by-History (Tu et al., 2023).

It leaves out the paper's step that selects the best constraints. Always label it "simplified".
"""

import numpy as np
import pandas as pd

from steps.s4_score import MIN_PAST_VALUES, comparable_metrics, floor_for


def chebyshev_limit(target_false_alarm_rate: float) -> float:
    """Chebyshev: at most 1/k^2 of values lie more than k standard deviations from the mean."""
    return 1 / np.sqrt(target_false_alarm_rate)


def score_avh(profile: pd.Series, month: str, history: pd.DataFrame,
              detector: dict) -> tuple[float, str]:
    """Largest distance from the mean, in standard deviations, and the metric that caused it."""
    scores = {}
    for name, (kind, value, past) in comparable_metrics(profile, month, history).items():
        if np.isnan(value) or len(past) < MIN_PAST_VALUES:
            continue
        if kind == "count":
            value, past = np.log(value), np.log(past)
        mean = float(past.mean())
        scores[name] = abs(value - mean) / (float(past.std()) + floor_for(kind, mean, detector))
    worst = max(scores, key=scores.get)
    return scores[worst], worst
