"""Facts about the data that the paper uses, saved as tables. Reads 2022 to 2025 only."""

import duckdb
import pandas as pd

from experiments.evaluate import score_method_month
from experiments.final_test import load_frozen
from steps.s1_load import ROOT, list_months, load_config, month_path, read_manifest
from steps.s3_profile import FEES, load_profiles

SHARES = ["negative_fare", "share_vendorid_7", "share_payment_type_0", "total_mismatch"]


def raw_types(month: str, con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    """Column names and exact types as they are in the file."""
    return {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{month_path(month)}')").fetchall()}


def summary(months: list[str], profiles: pd.DataFrame, manifest: dict) -> list[tuple[str, object]]:
    """One line per fact."""
    rows = profiles["rows"].astype(int)
    trips = {k: r for k, r in manifest.items() if k.endswith(".parquet")}
    sizes = pd.Series({k: int(r["size_bytes"]) for k, r in trips.items()}) / 1e6
    january = profiles.loc["2024-01"]
    per_year = rows.groupby(rows.index.str[:4]).sum()
    vendor_5, vendor_7 = profiles["share_vendorid_5"], profiles["share_vendorid_7"]
    first_7 = vendor_7[vendor_7 > 0].index[0]
    with duckdb.connect() as con:
        types = {m: raw_types(m, con) for m in months}
        before, after = types["2023-01"], types["2023-02"]
        renamed = sorted(set(before) ^ set(after))
        lower = {k.lower(): v for k, v in after.items()}
        retyped = [k for k, v in before.items() if lower[k.lower()] != v]
        zones = con.execute(f"SELECT count(*) FROM read_csv('{ROOT / load_config()['paths']['zones']}')").fetchone()[0]
        parts = " + ".join(f"coalesce({c}, 0)" for c in FEES if c != "cbd_congestion_fee")
        by_vendor = con.execute(
            f"SELECT VendorID, avg((abs(total_amount - ({parts})) > 0.01 + 1e-6)::INT) FROM "
            f"read_parquet('{month_path('2024-01')}') WHERE payment_type <> 0 GROUP BY 1 ORDER BY 1").fetchall()
    return [
        ("trip files", len(trips)), ("rows 2022 to 2025", rows.sum()),
        *((f"rows {y}", n) for y, n in per_year.items()),
        ("smallest month", rows.idxmin()), ("rows in smallest month", rows.min()),
        ("largest month", rows.idxmax()), ("rows in largest month", rows.max()),
        ("smallest file MB", sizes.min()), ("largest file MB", sizes.max()), ("total size GB", sizes.sum() / 1000),
        ("first download UTC", min(r["downloaded_at_utc"] for r in manifest.values())),
        ("last download UTC", max(r["downloaded_at_utc"] for r in manifest.values())),
        *((f"columns {y}", " ".join(sorted({str(len(types[m])) for m in months if m[:4] == y}))) for y in per_year.index),
        ("names that change in February 2023", " ".join(renamed)), ("columns with a new exact type in February 2023", len(retyped)),
        ("taxi zones", zones),
        ("January 2024 rows", int(january["rows"])), ("January 2024 zero distance share", january["zero_distance"]),
        ("January 2024 negative fare share", january["negative_fare"]),
        ("January 2024 null passenger count share", january["null_passenger_count"]),
        ("first month of VendorID 7", first_7), ("trips of VendorID 7 in that month", round(vendor_7[first_7] * rows[first_7])),
        ("months with VendorID 5", int((vendor_5 > 0).sum())),
        ("lowest total_mismatch share of all months", profiles["total_mismatch"].min()),
        ("highest total_mismatch share of all months", profiles["total_mismatch"].max()),
        *((f"January 2024 total_mismatch share, VendorID {v}, without payment type 0", s) for v, s in by_vendor),
    ]


def main() -> None:
    config = load_config()
    tables = ROOT / config["paths"]["tables"]
    manifest = read_manifest(ROOT / config["paths"]["manifest"])
    months = list_months(config["months"]["history"]["start"], config["months"]["test"]["end"])
    profiles = load_profiles(months)
    pd.DataFrame(manifest.values()).to_csv(tables / "data_manifest.csv", index=False)
    pd.DataFrame(summary(months, profiles, manifest), columns=["fact", "value"]).to_csv(
        tables / "dataset_summary.csv", index=False)

    ours = load_frozen(config)["ours"]
    counts = {m: score_method_month("ours", m, [], [ours["chosen"]], config, True)[0]["metrics"]["status"].eq("scored").sum()
              for m in list_months(config["months"]["tuning"]["start"], months[-1])}
    profiles.loc[list(counts), SHARES].assign(scored_metrics=pd.Series(counts)).to_csv(
        tables / "monthly_shares.csv", index_label="month")

    # February 2024 with the starting settings: which metric decides if the fare rise is counted once?
    metrics = score_method_month("ours", "2024-02", [], [ours["start"]], config, True)[0]["metrics"]
    once = pd.read_csv(tables / "q3_last_year_parts.csv", index_col=0).loc["z_s_if_counted_once", "2024-02"]
    fare = "p95_fare_amount"
    changed = metrics["c"].copy()
    changed[fare] = min(metrics.loc[fare, "z_r"], float(once))
    warn = ours["start"]["tau_w"]
    pd.DataFrame([("score as designed", metrics["c"].max()), ("score if the rise is counted once", changed.max()),
                  ("metric that then decides", changed.idxmax()), ("warning limit", warn),
                  ("decision if counted once", "ACCEPT" if changed.max() < warn else "not ACCEPT")],
                 columns=["fact", "value"]).to_csv(tables / "february_2024_counted_once.csv", index=False)


if __name__ == "__main__":
    main()
