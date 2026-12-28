"""Three questions about the 2024 data, asked before tuning. Reads data only up to 2024."""

import duckdb
import numpy as np
import pandas as pd

from steps.s1_load import ROOT, list_months, load_config, month_path
from steps.s3_profile import load_profiles
from steps.s4_score import MAD_TO_STD, floor_for, mad, metric_reference, months_before, rolling_center, seasonal_expected

METRIC = "p95_fare_amount"
JFK_RATE_CODE = 2


def top_fare_table(months: list[str]) -> pd.DataFrame:
    """Per month: the 95th percentile fare, how many trips have exactly that fare, and how many are JFK."""
    rows = []
    with duckdb.connect() as con:
        for month in months:
            rows.append(con.execute(f"""
                WITH t AS (SELECT fare_amount AS fare, CAST(RatecodeID AS INTEGER) AS code
                           FROM read_parquet('{month_path(month)}') WHERE fare_amount IS NOT NULL),
                     p AS (SELECT quantile_cont(fare, 0.95) AS p95 FROM t),
                     j AS (SELECT mode(fare) AS jfk_fare FROM t WHERE code = {JFK_RATE_CODE})
                SELECT '{month}' AS month, any_value(p95) AS p95_fare, any_value(jfk_fare) AS usual_jfk_fare,
                       avg((code IS NOT DISTINCT FROM {JFK_RATE_CODE})::INT) AS share_jfk_trips,
                       avg((fare < jfk_fare)::INT) AS share_below_jfk_fare,
                       avg((fare <= jfk_fare)::INT) AS share_up_to_jfk_fare,
                       avg((code IS NOT DISTINCT FROM {JFK_RATE_CODE})::INT) FILTER (fare = jfk_fare)
                           AS jfk_share_at_that_fare
                FROM t, p, j""").df())
    return pd.concat(rows).set_index("month")


def expectation_parts(past: pd.Series, observed: float, month: str, detector: dict) -> dict:
    """Each part of the last-year expectation for one month."""
    k = detector["k_level"]
    window = [months_before(month, 12 + i) for i in range(1, k + 1)]
    parts = {
        "month": month,
        "same_month_last_year": past[months_before(month, 12)],
        "recent_months": ", ".join(f"{m}={v:.2f}" for m, v in past.iloc[-k:].items()),
        "recent_level": rolling_center(past, k),
        "year_ago_months": ", ".join(f"{m}={past[m]:.2f}" for m in reversed(window)),
        "year_ago_level": float(np.median(past[window])),
        "expected": seasonal_expected(past, month, k),
        "rolling_mad": mad(past.to_numpy()[-detector["k_spread"]:]),
    }
    # What if the fare rise were counted once? January and February 2023 already include it.
    once, spread = parts["same_month_last_year"], metric_reference(month, past, "level", detector)["spread_s"]
    parts |= {
        "observed": observed,
        "z_s_as_designed": abs(observed - parts["expected"])
        / (spread + floor_for("level", parts["expected"], detector)),
        "z_s_if_counted_once": abs(observed - once) / (spread + floor_for("level", once, detector)),
    }
    parts["level_change_added"] = parts["recent_level"] - parts["year_ago_level"]
    parts["rolling_spread_without_floor"] = MAD_TO_STD * parts["rolling_mad"]
    return parts


def main() -> None:
    tables = ROOT / load_config()["paths"]["tables"]
    detector = load_config()["detector"]
    months = list_months("2022-01", "2024-12")
    profiles = load_profiles(months)

    fares = top_fare_table(months)
    fares.to_csv(tables / "q1_p95_fare.csv")
    stuck = fares["p95_fare"] == fares["usual_jfk_fare"]
    summary = fares.assign(stuck=stuck, year=fares.index.str[:4]).groupby("year").agg(
        months=("stuck", "size"), months_stuck_on_jfk_fare=("stuck", "sum"),
        usual_jfk_fare=("usual_jfk_fare", "last"),
        lowest_jfk_share_at_that_fare=("jfk_share_at_that_fare", "min"))
    summary.to_csv(tables / "q1_p95_fare_summary.csv")
    codes = sorted(c for c in profiles if c.startswith("share_payment_type_"))
    period = profiles.loc["2023-12":"2024-06"]
    # A share can fall only because another one grew, so trips per day are saved as well
    per_day = period[codes].mul(period["rows_per_day"], axis=0)
    per_day.columns = [c.replace("share", "trips_per_day") for c in codes]
    period[codes].join(per_day).to_csv(tables / "q2_payment_type_shares.csv")
    parts = [expectation_parts(profiles.loc[:months_before(m, 1), METRIC],
                               profiles.loc[m, METRIC], m, detector) for m in ("2024-01", "2024-02")]
    pd.DataFrame(parts).set_index("month").T.to_csv(tables / "q3_last_year_parts.csv")
    for name in ("q1_p95_fare_summary", "q2_payment_type_shares", "q3_last_year_parts"):
        print(f"--- {name}.csv\n{pd.read_csv(tables / f'{name}.csv', index_col=0).round(4).to_string()}")


if __name__ == "__main__":
    main()
