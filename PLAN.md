# Implementation plan: calendar-aware data quality validator for NYC taxi data

**For:** a coding agent working in an empty folder on a MacBook (Apple Silicon, M2 Max).
**Owner:** Ahmad. **Goal:** a runnable pipeline in Jupyter plus a fair comparison against baselines.
**Results must be final by:** Wednesday 30 December 2026, end of day.

---

## 0. How to work

1. Read this whole file before writing code.
2. Work through the stages in section 9 **in order**. After each stage, run its checks, show the output, and **stop until Ahmad says continue**.
3. Never invent, estimate or hand-type a result. Every number must come from code you ran.
4. If something here is impossible or looks wrong (a dead URL, a missing column, a check that fails), stop and explain what you found. Do not quietly change the design or adjust code to force a check to pass.
5. Record every deviation from this plan in `DECISIONS.md`: what changed, and why.

Out of scope: GATE, deep learning, green taxi data, cleaning or repairing rows, web UI, database servers, cloud. Do not write or edit the research paper.

---

## 1. What we are building

NYC publishes one file of yellow taxi trips per month. A file can be damaged (nulls, wrong units, missing days). It can also look strange for a genuine reason (holidays, a new city fee). The pipeline tells the two apart.

For each month:

1. Turn about 3 million rows into roughly 50 numbers, the **profile**.
2. Compare each number with **recent months** (rolling reference) and with the **same month last year** (seasonal reference).
3. A number is suspicious only if **both** comparisons say so.
4. The month takes the score of its **worst** number, then gets a decision: **ACCEPT**, **WARN** or **QUARANTINE**.
5. A dated **registry** of known changes stops expected changes from causing a quarantine.

There is no model training in our method. It uses medians and MAD (median absolute deviation).

---

## 2. Architecture

```mermaid
flowchart TD
    A[TLC website<br/>monthly Parquet] --> B[s1_load<br/>download + checksum]
    B --> C[s2_schema<br/>check columns]
    C --> D[s3_profile<br/>month to one row of numbers]
    D --> E[(profiles.parquet)]
    E --> F[s4_score<br/>rolling + seasonal]
    R[registry.yaml] --> C
    R --> F
    F --> G[s5_decide<br/>ACCEPT / WARN / QUARANTINE]
    C --> G
    G --> H[s6_report<br/>report per month]
    G --> I[(history of released months)]
    I --> F
```

One Python file per step. Each file exposes a few plain functions. The notebooks only call those functions and show results, so no logic lives in a notebook. Keep it simple: functions, no class hierarchies, no layers or interfaces.

```text
taxi-dq/
  PLAN.md  CLAUDE.md  README.md  DECISIONS.md  requirements.txt  .gitignore
  config.yaml          all settings: paths, windows, thresholds, seed
  metrics.yaml         every profile metric: name, kind, scored or not
  registry.yaml        known changes; READ BY THE DETECTOR
  events.yaml          real-event labels; READ ONLY BY THE EVALUATION
  notebooks/
    1_pipeline.ipynb     load -> schema -> profile -> score -> decide -> report
    2_experiments.ipynb  corrupt -> tune -> compare -> ablate -> figures
  steps/
    s1_load.py  s2_schema.py  s3_profile.py  s4_score.py  s5_decide.py  s6_report.py
    pipeline.py          runs s1 to s6 over months in time order
  experiments/
    corrupt.py  evaluate.py  figures.py
    baseline_rules.py  baseline_knn.py  baseline_avh.py  baseline_prophet.py
  tests/
  data/raw/  data/holdout/  data/manifest.csv      (data/ is git-ignored)
  results/profiles/  results/reports/  results/tables/  results/figures/
```

Do not name any file `profile.py`: it clashes with a Python standard library module.

---

## 3. Data

| Use | Months | Folder |
| --- | --- | --- |
| History only | 2022-01 to 2023-12 | `data/raw/` |
| Tuning | 2024-01 to 2024-12 | `data/raw/` |
| Main test | 2025-01 to 2025-12 | `data/raw/` |
| Held out, final run only | every 2026 month available | `data/holdout/` |

- Files: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_YYYY-MM.parquet`
- Zones: `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`
- `data/manifest.csv`: file, URL, download time (UTC), size in bytes, SHA-256.
- Skip files already present with a matching checksum. Retry failed downloads. Write to a temporary name, then rename.
- **2026 is locked.** Downloading and hashing are allowed. No code may read the contents of `data/holdout/` unless `allow_holdout=True` is passed, and Ahmad must ask for it. Do not look at the 2026 schema either.

- **2025 may not be scored yet.** Until the settings are frozen in Stage 5, months after `last_scored_month` (config setting, 2024-12) may not be scored, decided or reported. The code enforces this. Building their profiles is allowed. After the freeze is committed, the setting moves to 2025-12.

Known facts about these files:

- The airport fee column is `airport_fee` up to January 2023 and `Airport_fee` from February 2023. Lower-case all names.
- Number types differ between months (for example integer in one file and double in another). That is not a schema problem. Compare type **families**: number, text, timestamp.
- `cbd_congestion_fee` first appears in January 2025.
- Expect fares to shift around December 2022 and January 2023, when taxi fares went up.

---

## 4. Tools

Python 3.12 or newer in a virtual environment, with: `duckdb pandas numpy pyarrow pyyaml requests scikit-learn prophet matplotlib jupyterlab nbconvert ipykernel pytest`.

Pin exact versions in `requirements.txt`. The design was prototyped with Python 3.13, duckdb 2.0.1, pandas 3.0.5, scikit-learn 1.9.1 and prophet 1.6.0. No GPU is needed.

DuckDB runs inside Python and reads Parquet directly. Do not load trips into pandas, and do not copy them into another database. Only profiles (one row per month) go into pandas.

---

## 5. The steps

### s1_load.py
`download_all(config)`, `list_months(start, end, allow_holdout=False)`, `month_path(month)`.

### s2_schema.py
`check_schema(columns, month, registry)` returns missing columns, extra columns, changed type families, and `schema_ok`.

- The reference schema is the set of columns in 2023, after lower-casing.
- A missing required column, or a changed type family, means `schema_ok = False`.
- An extra column means `schema_ok = False` unless a registry entry covers it.
- A column that is present but completely empty has type family `unknown`. This is not a schema error; note it in the report. Its null share is still scored. A missing column is still an error.

### s3_profile.py
`build_profile(source, month)` returns one row of numbers. It must work on a file **and** on a DuckDB temp table, because the experiments profile corrupted copies.

- Use exact quantiles (`quantile_cont`), not approximate ones, so results are repeatable.
- If a column is absent, its metrics are empty (NaN), not 0 or 1.
- If a category code does not occur in a month, its share is 0.
- Cache to `results/profiles/`. A month's profile never changes, so compute it once.

| Kind | Metrics that are scored |
| --- | --- |
| count | `rows_per_day` = rows / calendar days in the month |
| days | `days_missing` = calendar days of the month with no pickups |
| ratio, nulls | null share of `passenger_count`, `trip_distance`, `fare_amount`, `total_amount`, `payment_type`, `pulocationid`, `dolocationid`, `congestion_surcharge`, `airport_fee`, `cbd_congestion_fee` |
| ratio, rules | share of rows with: negative fare; negative total; zero distance; drop-off before pickup; pickup outside the file's month; speed over 100 mph (only where duration > 0); zero passengers; pickup zone not in the zone table; drop-off zone not in the zone table; total differs from the sum of its parts by more than 0.01 (treat null or absent parts as 0; this is normal in TLC data, so never call it an error) |
| ratio, other | share of pickups from 00:00 to 05:59; exact duplicate share |
| ratio, codes | share of each code in `vendorid`, `ratecodeid`, `payment_type` |
| level | median and 95th percentile of `trip_distance`, `fare_amount`, `tip_amount`, `total_amount`, trip duration in minutes |

Also store, but do **not** score with our method: min, max, mean, standard deviation, distinct count and most-frequent-value share for each numeric column. The k-NN baseline needs them.

### s4_score.py
`score_month(profile, month, history, registry, config)` returns a score per metric and the month score.

**Value used.** Count: `x = ln(value)`. All other kinds: `x = value`.

**Floor.** Many metrics barely move, so their MAD is almost 0 and tiny changes would explode the score. Add a floor:

| Kind | floor |
| --- | --- |
| count | 0.02 |
| ratio | 0.001 |
| days | 0.1 |
| level | the larger of 0.01 and 2% of the reference value |

Multiply every floor by `floor_scale` from the config.

**Rolling reference.** Using released months before `t` only:
- `center_R` = median of the last `k_level` values.
- `spread_R` = 1.4826 x MAD of the last `k_spread` values + floor. The MAD is measured around the median of those same `k_spread` values, not around `center_R`.
- `z_R` = |x - center_R| / spread_R.

**Seasonal reference.**
- `expected_S(t)` = x(t-12) + median of the last `k_level` values - median of x(t-13) ... x(t-12-k_level).
- Known limit, kept on purpose: when a level change happened between the year-ago window and x(t-12), it is counted twice. This raised the January and February 2024 expectations of `p95_fare_amount`.
- `spread_S` = 1.4826 x MAD of the last `k_spread` past errors `x(u) - expected_S(u)`, for u < t, + floor. The MAD is measured around the median of those same past errors.
- `z_S` = |x - expected_S| / spread_S.
- With fewer than `n_min` past errors, use `spread_R`.
- If x(t-12) or the year-ago window is unavailable, use the rolling score alone and mark the metric `seasonal_unavailable`.

**Combined.** `c = min(z_R, z_S)`. A metric with fewer than 4 past values is not scored; mark it `not_enough_history`.

**Month score** = the largest `c` among metrics **not** covered by the registry. No weights and no adding.

**Registry.** Covered metrics are still scored and shown in the report, but can cause at most a WARN. An entry counts for month `t` only if `start_month <= t <= end_month` **and** `known_from` is no later than 60 days after month `t` ends, roughly when TLC publishes the file. This prevents using knowledge from the future.

```yaml
- id: congestion-pricing
  type: policy
  start_month: 2025-01
  end_month: 2025-03          # after 3 months the rolling reference has adapted
  known_from: 2025-01-05
  columns: [cbd_congestion_fee]
  metrics: [null_cbd_congestion_fee, p50_total_amount, p95_total_amount, total_mismatch]
  evidence: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- id: vendor-7
  type: code
  start_month: 2024-12
  end_month: 2025-03
  known_from: 2025-03-18      # data dictionary date, so it applies from the January 2025 file, not December
  metrics: [share_vendorid_7]
  evidence: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf
```

A column entry in the registry stays valid after `end_month`: the new column is part of the schema from then on. Holidays and storms do **not** go in the registry. Handling them is the seasonal reference's job, and they are labelled in `events.yaml`.

### s5_decide.py
```text
QUARANTINE  if schema_ok is False, or month score >= tau_q
WARN        else if any metric (covered or not) has c >= tau_w
ACCEPT      otherwise
```

### Which months enter the history
Setting `history_policy`:

- `reviewed` (**default**): ACCEPT enters. WARN and QUARANTINE wait for a person, who releases or rejects them. In the experiments the reviewer is simulated: genuine TLC months are released after being scored, and injected corruptions are always rejected. Count the reviews needed on genuine months and report it as the human cost.
- `auto_warn`: ACCEPT and WARN enter automatically; QUARANTINE never does.
- `never`: only ACCEPT enters, with no reviewer.

All 2022 and 2023 months enter the history as trusted under all three policies. The policies apply from January 2024 onward.

Keep all three; the ablation compares them. `never` is known to be risky: in the prototype, one genuine fare rise kept every later month out of the history, and the detector then flagged every month that followed.

### s6_report.py
Per month, a JSON file and a short Markdown file: decision, month score, and the 10 highest metrics with observed value, both expectations, `z_R`, `z_S`, `c` and any registry entry. Add one plain sentence giving the reason.

### pipeline.py
`run_pipeline(months, config)` processes months **in time order**. When scoring month `t`, only months before `t` may be visible. Profiles may be computed in advance; scoring may not. It refuses months after `last_scored_month`.

### Starting settings
```yaml
k_level: 3
k_spread: 12
n_min: 6
floor_scale: 1.0
tau_q: 5.0
tau_w: 2.5          # always tau_q / 2
history_policy: reviewed
seed: 42
```

---

## 6. Injected errors (`experiments/corrupt.py`)

Corrupt a copy inside DuckDB (a temp table), profile it, and keep only the profile. Never write corrupted trips to disk or touch the raw files.

| Name | What it does |
| --- | --- |
| `null_fare` | `fare_amount` becomes null |
| `km` | `trip_distance` x 1.609344 |
| `cents` | `fare_amount` x 100 |
| `negative` | `fare_amount` becomes negative |
| `bad_zone` | `pulocationid` becomes 999 |
| `remap_code` | `payment_type` 1 becomes 2 |
| `swap` | `trip_distance` and `fare_amount` exchanged |
| `shift_hour` | both timestamps + 1 hour |
| `shift_month` | both timestamps + 1 month |
| `duplicate` | chosen rows appear twice |
| `drop_days` | the last days of the month removed (that share of days, at least 1) |
| `drop_column` | `trip_distance` removed |
| `rename_column` | `trip_distance` renamed to `distance` |

The first 11 run at **1%, 10% and 50%**; the last two have no intensity. That gives **35 scenarios per month**, over 24 months (2024 and 2025): 840 corrupted profiles. Expect about an hour in total. Cache them, and support a quick mode with 3 months and 5 scenarios.

Choose rows repeatably, not with `random()`:

```sql
SELECT CASE WHEN hash(file_row_number, 42) % 10000 < 100   -- 1%
            THEN NULL ELSE fare_amount END AS fare_amount, ...
FROM read_parquet('data/raw/yellow_tripdata_2024-01.parquet', file_row_number = true)
```

Also build **persistent** cases: `null_fare`, `km` and `duplicate` at 10%, each lasting six months in a row from April 2025.

---

## 7. Baselines

Every method gets the same profiles, months, corruptions and metrics. Each returns a score per month (higher is worse) and a threshold. For baselines, a missing required column is always a quarantine, and an extra column is ignored.

| Name | Method | Settings as published or first written |
| --- | --- | --- |
| **B0 Static rules** | Limits written once from 2022 and 2023, never updated. For each rule and null share, the limit is `tolerance` x the highest monthly share in those years (at least 0.001). Daily rows must stay within 0.8 x the lowest and 1.2 x the highest month. Codes never seen in those years count as a violation share. Score = the largest value / limit ratio | tolerance 1.5; quarantine when score > 1 |
| **B1 k-NN** (Redyuk et al., 2021) | Per column: completeness, distinct count, top-value share, min, max, mean, std. Scale to 0-1 on past months. Score = mean Euclidean distance to the 5 nearest past months, divided by the 99th percentile of the same distance among past months, leaving each month out of its own neighbours. Refit every month | k = 5; quarantine when score > 1 |
| **B1-yoy** (our variant of B1, added 2026-12-28 after the other methods were frozen) | Same k-NN as B1, but the inputs are our scored metrics, each minus its value in the same month one year earlier (difference of logs for counts) | k = 5; quarantine when score > 1; same grid and rule as B1 |
| **B2 AVH-lite** (simplified from Tu et al., 2023) | Per metric: abs(x - mean) / (std + floor) over all past months, taking the worst metric. Limit from Chebyshev's inequality, 1 / sqrt(target false-alarm rate) | target 1%, so the limit is 10 |
| **B3 Prophet** (extra) | Per metric: fit on past months only, forecast one month. Score = abs(x - forecast) / (half-width of the 95% interval + floor), taking the worst metric | `yearly_seasonality=3`, weekly and daily off, fixed seed |

- Use the same floors and metric list for ours, B2 and B3.
- Baselines may use every genuine month before `t` as history.
- Write B0 as simple YAML rules over the profile. The full Great Expectations package is not needed.
- Prophet warns when it has under two years of data; log it once. Fit once per month and metric, then reuse the forecast for every corrupted copy.
- Label B2 "simplified" everywhere. It leaves out the paper's constraint-selection step.

---

## 8. Evaluation (`experiments/evaluate.py`)

A corrupted month is a **positive**. A genuine month is a **negative**, including unusual genuine months. A method predicts positive when it says QUARANTINE.

**Main metric: paired F1.** For each of the 35 scenarios, compare the 12 corrupted copies with the 12 genuine months: `F1 = 2TP / (2TP + FP + FN)`. Then average the 35 values.

Do not use one pooled F1 as the main number. With 420 corrupted copies against 12 genuine months, a method that flags *everything* scores 0.986 pooled. In paired F1 it scores 0.667.

**Also report:**
- False alarms on genuine months, as counts (such as 1/12), and separately on the months in `events.yaml`.
- Recall by corruption type and intensity.
- Average precision per scenario, then averaged. It needs no threshold.
- Alert rate: how often genuine months get WARN or QUARANTINE.
- Persistent cases: months until the first quarantine, and how many of the six were caught.
- Seconds per month for profiling and for scoring.
- Paired F1 with and without the two schema scenarios, since those are caught by the schema check alone.

**Tuning, on 2024 only.** This rule is the same for every method. It replaced the first rule on 2026-12-28, after the 2024 results of our method were seen, and before any baseline was built or any 2025 month was scored.
1. Take all settings within 0.01 of that method's best paired F1.
2. Pick the one with the fewest genuine months needing a review. For a baseline without a WARN level, a review is a genuine month it flags.
3. Break ties by fewer false alarms, then by the higher threshold.

Reason: the first rule (best paired F1, then fewer false alarms, then the higher threshold) chose settings for our method that sent 11 of 12 genuine months to a person, for a lead of 0.006 over settings that need 6. The first rule's choice for our method (`k_spread` 3, `floor_scale` 2, `tau_q` 3) is kept, and both are reported on 2025.

| Method | Grid |
| --- | --- |
| Ours | `k_spread` 3, 6, 12; `floor_scale` 0.25, 0.5, 1, 2; `tau_q` 2, 2.5, 3, 4, 5, 6, 8, 10, 15 |
| B0 | tolerance 1.1, 1.25, 1.5, 2, 3, 5 |
| B1 | threshold 0.8, 1, 1.25, 1.5, 2, 3 |
| B2 | limit 2, 2.5, 3, 4, 5, 6, 8, 10, 15; `floor_scale` as ours |
| B3 | threshold 1, 1.5, 2, 3, 4, 5, 8; `floor_scale` as ours |

Save the choices to `results/tables/frozen_settings.yaml` and commit it **before** computing any 2025 result. Report every method twice: with its starting or published settings, and tuned.

**Ablation on 2025, our method only:**
1. Rolling only, seasonal only, and both (`min`).
2. With and without the registry.
3. `k_spread` 3 and 12.
4. History policy: `reviewed`, `auto_warn`, `never`.
5. "Either comparison warns": WARN when just one of `z_R` or `z_S` reaches `tau_w`. Compare alert rates, since this changes only WARN.

**Added on 2026-12-28, before any 2025 month was scored:**
- The main 2025 table includes ours with the registry, without it, and with the first rule's settings (3 / 2 / 3), and every other method with starting and chosen settings. B1-yoy is an extra method, not a published baseline.
- Uncertainty: the 12 months are drawn again 2,000 times with a fixed seed. A month and its damaged copies stay together. This gives a 95% range for each paired F1 and for the difference between ours and each other method.
- Extra test: `km` with distances rounded to 2 decimals. The unrounded `km` stays the main result.
- Every genuine 2025 month that a method flags is listed with its metric, values, and whether it is an event month.

**`events.yaml`** (evaluation labels only): 2023-09, 2023-11, 2023-12, 2024-02, 2024-11, 2024-12, 2025-01, 2025-07, 2025-11, 2025-12.

**Report honestly.** If a baseline beats our method, say so and show where. Do not retune after seeing 2025. A simple baseline may well win; that is a valid result.

---

## 9. Stages and checks

| Stage | Build | Done when | Target |
| --- | --- | --- | --- |
| 0 | Folders, git, `requirements.txt`, configs, `CLAUDE.md`, first `README.md` | Environment installs from scratch; `pytest` runs | Mon 28 Dec |
| 1 | `s1_load` | 48 files from 2022 to 2025 plus the zone table are present, and the manifest is complete | Mon 28 Dec |
| 2 | `s2_schema`, `s3_profile` | Check A passes; 48 profiles saved | Tue 29 Dec |
| 3 | `s4` to `s6`, `pipeline.py`, notebook 1 | Check B passes; notebook 1 runs top to bottom, ending at December 2024 | Tue 29 Dec |
| 4 | `corrupt.py`, `evaluate.py`, our method tuned on 2024 | Check C passes; 840 corrupted profiles cached | Wed 30 Dec |
| 5 | B0, B1, B2, then B3 | Every method scored on the same months; settings frozen and committed | Wed 30 Dec |
| 6 | Set `last_scored_month` to 2025-12, then 2025 results, ablation, figures, notebook 2, final README | Check D passes | Wed 30 Dec |
| 7 | 2026 run, once | **Only when Ahmad asks** | after stage 6 |

If time runs short, cut in this order: Prophet, ablations 5 and 3, persistent cases. **Never cut B0, B1 or B2.**

**Check A: compare with numbers already measured by hand.**

| Item | Expected |
| --- | --- |
| Total rows 2023 / 2024 / 2025 | 38,310,226 / 41,169,720 / 48,722,602 |
| January 2024: rows | 2,964,624 |
| January 2024: zero distance | 60,371 |
| January 2024: negative fare | 37,448 |
| January 2024: null passenger count | 140,162 |
| January 2024: drop-off before pickup | 56 |
| January 2024: pickup outside the month | 18 |
| January 2024: exact duplicates / invalid pickup zones | 0 / 0 |
| Columns, 2023 and 2024 / 2025 | 19 / 20 |

If a number differs, TLC may have republished the file. Report the difference and stop.

**Check B: the scoring logic**, as tests on tiny made-up series:
- History 4, 5, 4.5 with `k_spread = 3` and floor 0: center 4.5; MAD 0.5 before the 1.4826 factor.
- A December that is unusual against autumn but matches last December gets a small `c`.
- A value far from both references gives QUARANTINE.
- A registered metric with a huge score gives WARN, not QUARANTINE.
- **No look-ahead:** changing any month after `t` does not change the result for `t`.
- After a permanent genuine step up, the `reviewed` policy returns to ACCEPT within a few months.

**Check C: the experiment itself:**
- Running the same corruption twice gives identical profiles.
- At 10%, the share of rows **selected** for corruption is between 9.8% and 10.2%. This is not the share of values that changed: `negative` and `remap_code` select rows whose value may not change.
- For `drop_days`, the number of days removed equals `max(1, round(share x days in the month))`.
- A fake method that flags everything gets a paired F1 of 0.667 (2/3).
- A fake method that never flags gets 0.
- Raw file checksums are unchanged.

**Check D: reproducibility:**
- `jupyter nbconvert --to notebook --execute` succeeds on both notebooks in a fresh environment.
- Every number in the README matches a file in `results/tables/`.

**Outputs of stage 6**
- `results/tables/`: `main_comparison.csv`, `recall_by_corruption.csv`, `false_alarms.csv`, `ablation.csv`, `persistent.csv`, `runtime.csv`, `frozen_settings.yaml`, `environment.txt` (CPU, RAM, OS, versions).
- `results/figures/` (PDF and PNG, readable in a narrow paper column and in greyscale):
  1. Month scores over time with both thresholds, decisions and event months marked.
  2. Paired F1 and false alarms per method.
  3. Recall heatmap: corruption and intensity by method.
  4. Ablation results.

---

## 10. Documents the agent must write

### CLAUDE.md, for coding agents, under about 80 lines
- What the project is, in three sentences.
- Commands: set up, test, run each notebook, quick mode.
- The file map, one line per file.
- Rules that must never be broken: no look-ahead; 2026 is locked; never edit `data/raw/`; tune on 2024 only; no hand-typed numbers; the detector never reads `events.yaml`; same inputs for every method.
- Style: small plain functions, type hints, short docstrings, settings in YAML, no logic in notebooks.
- Current stage, and what is next. Update it at the end of every stage.

### README.md, for people
Write for a reader who knows SQL and Python but is new to statistics.
- What problem this solves and why it matters.
- How it works, with the diagram and **one worked example** using real numbers from this project.
- Short plain definitions: profile, median, MAD, score, rolling and seasonal reference, registry, precision, recall, F1.
- How to install and run, with exact commands and expected run times.
- How to reproduce the main results.
- Folder guide, results table, and known limits.

---

## 11. First message to give the agent

```text
Read PLAN.md completely. Then do Stage 0 and Stage 1 only.
Follow the rules in section 0. When both stages pass their checks, show me the
output, list anything in the plan that you think is unclear or wrong, and stop.
```
