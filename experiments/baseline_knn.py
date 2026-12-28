"""B1, k-NN novelty detection on column statistics (after Redyuk et al., 2021)."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from steps.s3_profile import CODES, NUMERIC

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


def score_knn(profile: pd.Series, history: pd.DataFrame, models: dict) -> tuple[float, str]:
    """Distance to the nearest past months / usual distance, and the statistic that adds most.

    Statistics that are empty in this month or in any past month are left out. `models` keeps the
    fitted model for each set of statistics; share it only between copies of the same month.
    """
    past = column_statistics(history)
    now = column_statistics(profile.to_frame("now").T)
    usable = tuple(c for c in past if past[c].notna().all() and now[c].notna().all())
    if usable not in models:
        models[usable] = fit(past[list(usable)].astype(float))
    model = models[usable]
    row = model["scaler"].transform(now[list(usable)].astype(float))[0]
    squares = (model["scaled"] - row) ** 2
    distance, neighbours = nearest(squares)
    return distance / model["limit"], usable[int(squares[neighbours].sum(axis=0).argmax())]
