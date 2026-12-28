# Decisions and deviations from PLAN.md

| Date | Stage | What | Why |
| --- | --- | --- | --- |
| 2026-12-28 | 0 | This folder is the project root; there is no inner `taxi-dq/` folder. | `PLAN.md` and `.git` were already here. |
| 2026-12-28 | 0 | Python 3.13.15 comes from pyenv, chosen by `.python-version`. | Ahmad asked for no global Python install. |
| 2026-12-28 | 0 | Newest package versions are pinned. Some are newer than the prototype's. | The plan gives the prototype versions as information, not as a requirement. |
| 2026-12-28 | 0 | Added `pytest.ini`. | Lets tests import `steps` without changing paths in code. |
| 2026-12-28 | 1 | `month_path` also takes `allow_holdout`. | The plan put the lock only on `list_months`; a direct call could have got around it. |
| 2026-12-28 | 1 | `download_all` does not fetch 2026. | Stage 1 needs only 2022 to 2025. The 2026 download can be added when Ahmad asks for stage 7. |
| 2026-12-28 | 1 | The zone table is stored in `data/raw/`. | The plan gives its URL but no folder. |
| 2026-12-28 | 4 | Check C tests the share of rows selected, not changed. `drop_days` is checked by days removed: `max(1, round(share x days))`. | Approved by Ahmad. `negative` and `remap_code` can select rows whose value stays the same, and 3 of 31 days is 9.7%, outside the old limits. |
| 2026-12-28 | 3 | All 2022 and 2023 months are trusted history under all three policies, which apply from January 2024. | Approved by Ahmad. The plan did not say how the first months enter the history. |
| 2026-12-28 | 3 | Each MAD is measured around the median of its own window (`k_spread` values, or past seasonal errors). | Approved by Ahmad. The plan did not say which center to use. |
| 2026-12-28 | 2 | A fully empty column has type `unknown`: noted in the report, not a schema error, null share still scored. A missing column is still an error. | Approved by Ahmad. An empty column does not show its real type. |
| 2026-12-28 | 2 | Min, max, mean, standard deviation, distinct count and top share are computed in numpy from sorted value counts. Medians and 95th percentiles use `quantile_cont` as planned. | Adding decimals in parallel can change the last digits between runs, which would break Check C (identical profiles). |
| 2026-12-28 | 2 | `duplicate_share` counts only the extra copies: a row that appears twice counts once. | The plan did not define it. |
| 2026-12-28 | 2 | `total_mismatch` allows an extra 0.000001 above 0.01. | Stops computer rounding from counting a gap of exactly 0.01. |
| 2026-12-28 | 2 | A column with the wrong type family gives empty metrics, like an absent column. | The schema check already quarantines the month; this keeps the profile step from crashing. |
| 2026-12-28 | 2 | The profile also stores `rows`, not scored. One JSON file per month is the cache; `profiles.parquet` is the combined table. | Needed for Check A, and one file per month lets an interrupted run continue. |
| 2026-12-28 | 3 | Months after `last_scored_month` (2024-12) cannot be scored, decided or reported until the settings are frozen in stage 5. Notebook 1 ends there too. | Asked for by Ahmad, to keep the test year 2025 unseen. |
| 2026-12-28 | 3 | `total_mismatch` stays scored and is described as "total differs from the sum of its parts", never as an error. | Asked for by Ahmad. It is common in genuine TLC data. |
| 2026-12-28 | 3 | The seasonal reference needs x(t-12) and every month of the year-ago window. If one is missing, the metric is `seasonal_unavailable`. | The plan says "unavailable" without saying whether a partly filled window counts. |
| 2026-12-28 | 3 | The 2% level floor uses the rolling center for the rolling spread, and the seasonal expectation for the seasonal spread. | The plan says "the reference value"; each comparison has its own. |
| 2026-12-28 | 3 | A code not seen up to month t is left out of the scores of month t. | Otherwise a code that first appears later would show up in earlier reports, which is look-ahead. |
| 2026-12-28 | 3 | `metrics.yaml` has a plain label for each scored metric. | Used for the one-sentence reason in the reports. |
