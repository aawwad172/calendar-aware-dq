"""B1, k-NN novelty detection on column statistics (after Redyuk et al., 2021), and B1-yoy.

B1-yoy is our own variant: the same k-NN, but on year-over-year changes of our scored metrics.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from steps.s3_profile import CODES, NUMERIC
from steps.s4_score import comparable_metrics, months_before

K = 5
PERCENTILE = 99
STATISTICS = ("distinct", "top_share", "min", "max", "mean", "std")


def column_statistics(profiles: pd.DataFrame) -> pd.DataFrame:
    """The statistics the method uses, for every numeric column."""
    names = [f"{s}_{c}" for c in NUMERIC for s in STATISTICS] + [f"null_{c}" for c in NUMERIC]
    table = profiles.reindex(columns=names)
    for column in CODES:
        # Code shares are shares of all rows, so what is missing from their sum is the null share
        shares = profiles[[c for c in profiles if c.startswith(f"share_{column}_")]]
        table[f"null_{column}"] = (1 - shares.sum(axis=1)).where(profiles[f"distinct_{column}"].notna())
    return table


def nearest(squares: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean distance to the K nearest rows, and which rows they are. `squares`: rows x statistics."""
    distances = np.sqrt(squares.sum(axis=1))
    order = np.argsort(distances, kind="stable")[:K]
    return float(distances[order].mean()), order


def fit(past: pd.DataFrame) -> dict:
    """Scale the past months to 0-1 and find their usual distance to each other."""
    scaler = MinMaxScaler().fit(past)
    scaled = scaler.transform(past)
    own = [nearest((np.delete(scaled, i, axis=0) - scaled[i]) ** 2)[0] for i in range(len(scaled))]
    return {"scaler": scaler, "scaled": scaled, "limit": float(np.percentile(own, PERCENTILE))}


def compare_with_past(now: pd.DataFrame, past: pd.DataFrame, models: dict) -> tuple[float, str]:
    """Distance to the nearest past months / usual distance, and the input that adds most.

    Inputs that are empty in this month or in any past month are left out. `models` keeps the
    fitted model for each set of inputs; share it only between copies of the same month.
    """
    usable = tuple(c for c in past if past[c].notna().all() and now[c].notna().all())
    if usable not in models:
        models[usable] = fit(past[list(usable)].astype(float))
    model = models[usable]
    row = model["scaler"].transform(now[list(usable)].astype(float))[0]
    squares = (model["scaled"] - row) ** 2
    distance, neighbours = nearest(squares)
    return distance / model["limit"], usable[int(squares[neighbours].sum(axis=0).argmax())]


def score_knn(profile: pd.Series, history: pd.DataFrame, models: dict) -> tuple[float, str]:
    """B1: k-NN on column statistics."""
    return compare_with_past(column_statistics(profile.to_frame("now").T),
                             column_statistics(history), models)


def yearly_changes(profile: pd.Series, month: str,
                   history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each scored metric minus its value 12 months earlier: for this month, and for past months.

    Counts use the difference of the logs. Past months without a year-ago month are left out.
    """
    year_ago = months_before(month, 12)
    rows = [m for m in history.index if months_before(m, 12) in history.index]
    earlier = [months_before(m, 12) for m in rows]
    now, past = {}, {}
    for name, (kind, value, known) in comparable_metrics(profile, month, history).items():
        if kind == "count":
            value, known = np.log(value), np.log(known)
        known = known.reindex(history.index)
        now[name] = value - known.get(year_ago, np.nan)
        past[name] = known[rows].to_numpy() - known[earlier].to_numpy()
    return pd.DataFrame(now, index=["now"]), pd.DataFrame(past, index=rows)


def score_knn_yoy(profile: pd.Series, month: str, history: pd.DataFrame,
                  models: dict) -> tuple[float, str]:
    """B1-yoy: k-NN on year-over-year changes."""
    return compare_with_past(*yearly_changes(profile, month, history), models)
