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
| 2026-12-28 | 4 | Added 2 to the `floor_scale` grid (0.25, 0.5, 1, 2) for our method and every baseline with floors. Decided before any tuning ran. | Asked for by Ahmad. `p95_fare_amount` had a MAD of 0, so its spread was only the floor. |
| 2026-12-28 | 4 | Every reported number is saved in `results/tables/`, and the file is named next to the number. | Asked for by Ahmad. |
| 2026-12-28 | 4 | If setting combinations are still equal after paired F1, false alarms and threshold, the higher average precision wins. | The plan's tie-breaks do not separate `k_spread` and `floor_scale`. |
| 2026-12-28 | 4 | `remap_code` changes only selected rows that have payment_type 1, and `negative` uses `-abs(fare)`. `drop_days` counts days by pickup date. | Follows the plan's wording; written down so the paper can state it exactly. |
| 2026-12-28 | 4 | `shift_month` clamps dates that do not exist (31 January becomes 29 February). | This is how the database adds a month. |
| 2026-12-28 | 4 | Recall is also reported without the genuine months that are already flagged. | A flagged month stays flagged when damaged, so its copies look caught even if the damage was not noticed. |
| 2026-12-28 | 4 | References are stored and reused between damaged copies of one month. The 2024 reports stayed byte-for-byte the same. | Faster tuning with the same results. |
| 2026-12-28 | 5 | New settings rule for every method: among settings within 0.01 of the best paired F1 on 2024, take the fewest reviews, then fewer false alarms, then the higher threshold. The old rule's choice for our method (3 / 2 / 3) is also reported on 2025. | Approved by Ahmad. The old rule needed 11 of 12 reviews for a lead of 0.006. **The rule was changed after seeing our 2024 results, so the paper must say so.** No baseline existed and no 2025 month had been scored. |
| 2026-12-28 | 5 | The seasonal reference still counts a level change twice when it falls between the year-ago window and the same month last year. | Approved by Ahmad. Kept as a known limit, because a redesign would be fitted to a month already seen. |
| 2026-12-28 | 5 | The stage 4 tables of our method moved to `results/tables/stage4/`. There, "tuned" means the old rule. | Keeps them apart from the tables made with the new rule. |
| 2026-12-28 | 5 | Choices made for each baseline are listed in `results/tables/baseline_choices.md`. B0 also checks exact duplicates and missing days. | The papers and the plan leave them open. The two extra rules make B0 stronger, not weaker. |
| 2026-12-28 | 5 | If settings are still equal after the new rule's three steps, the higher average precision wins. | It separated two equal settings of B2 (`floor_scale` 0.25 and 0.5). |
| 2026-12-28 | 5 | B1's chosen threshold is the lowest of its grid. The grid was not extended; lower values are shown in `results/tables/B1_knn_2024_below_grid.csv` for information only. | The grid was fixed in the plan before tuning. |
| 2026-12-28 | 5 | Added B1-yoy: B1's k-NN on year-over-year changes of our scored metrics. Same grid and rule as B1. It was added after the other methods were frozen and their 2024 results seen; no 2025 month had been scored. No other method changed. | Asked for by Ahmad. B1 has no year-over-year view and no statistics for times or row counts. B1-yoy shows whether a simple k-NN does better when it gets our metrics and a comparison with last year. |
| 2026-12-28 | 6 | `last_scored_month` moves to 2025-12. Settings stay as frozen in commit b3c62bd. All stage 6 code was tested on 2024 first, where it gave the known results. | Ahmad asked to start stage 6. 2025 is scored with code that was already checked. |
| 2026-12-28 | 6 | "Without the registry" means without it everywhere. The new 2025 column is then an unknown extra column, which is a quarantine by the plan's schema rule. A second row, "registry for columns only", accepts the column but does not cover any metric. | Decided before seeing 2025. The first row alone would not show whether the registry helps the scores. |
| 2026-12-28 | 6 | In the ablation, the policies `auto_warn` and `never` decide every genuine month from January 2024 in order. Damaged copies are scored against the history that policy built. | The history then differs from the shortcut used for `reviewed`. |
| 2026-12-28 | 6 | Persistent errors: a flagged month (WARN or QUARANTINE for ours) is rejected and leaves a gap. An unnoticed one enters the history. The same rule holds for every method. | There are no genuine versions of those months to use as history. |
| 2026-12-28 | 6 | B1 catches `km` at 1% because of the distinct count of `trip_distance` (all 12 months of 2024): multiplying gives unrounded values. An extra table uses `km` rounded to 2 decimals. | Asked for by Ahmad. The original result stays the main one. |
| 2026-12-28 | 6 | The pipeline, the reports and notebook 1 now use the frozen settings chosen on 2024. `config.yaml` keeps the starting settings. | Reports should show the method as tested. Earlier reports used the starting settings. |
| 2026-12-28 | 6 | Result tables in the README are written by `experiments/readme_tables.py`. | No number is typed by hand, and Check D can compare them. |
