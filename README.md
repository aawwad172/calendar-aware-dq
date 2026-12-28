# Calendar-aware data quality check for NYC taxi data

New York City publishes one file of yellow taxi trips per month. A file can be **damaged** (missing days, wrong units, empty values). It can also look strange for a **genuine** reason (a holiday, a new city fee). This project tells the two apart, so bad files are stopped and good ones are not.

> Work in progress: all methods are tuned on 2024, but the final test on 2025 has not been run. Results will be added when they have been computed.

## How it works

1. Summarise about 3 million trips as roughly 50 numbers, the month's **profile**.
2. Compare each number with recent months, and with the same month last year.
3. A number is suspicious only if **both** comparisons say so.
4. The worst number decides: **ACCEPT**, **WARN** or **QUARANTINE**.

Example: December always has unusual traffic. It differs from autumn, but matches last December, so it is not flagged.

## Install

You need [pyenv](https://github.com/pyenv/pyenv), a tool that keeps separate Python versions side by side. Run from this folder:

```bash
pyenv install -s                 # the version in .python-version, if missing
~/.pyenv/versions/$(cat .python-version)/bin/python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

## Download the data

```bash
.venv/bin/python -m steps.s1_load
```

This saves the 48 monthly files for 2022 to 2025 and the zone table in `data/raw/`, and lists each file's checksum (a fingerprint that shows whether a file changed) in `data/manifest.csv`. It is safe to run again: unchanged files are skipped.

## Build the profiles

```bash
.venv/bin/python -m steps.s3_profile
```

This turns each month into one row of numbers in `results/profiles/`. Months that are already done are skipped.

## Score the months

```bash
.venv/bin/python -m steps.pipeline
```

This writes one report per month to `results/reports/`. To see every step with its output, open `notebooks/1_pipeline.ipynb` with `.venv/bin/jupyter lab`.

For now, scoring stops at December 2024. The year 2025 is the final test, so it stays unseen until the settings are fixed.

## Run the experiment

```bash
.venv/bin/python -m experiments.corrupt      # 840 damaged copies, a few minutes
.venv/bin/python -m experiments.baseline_prophet   # forecasts for one of the baselines, under a minute
.venv/bin/python -m experiments.evaluate     # tune and compare all methods on 2024, about a minute
```

The first command damages copies of each month in memory, for example by emptying 10% of the fares, and keeps only their profiles. The last one measures, for our method and four others, how many damaged copies are caught and how many good months are flagged by mistake. Add `--quick` to `corrupt` or `evaluate` for a short trial. Results go to `results/tables/`.

## Folders

| Path | Contents |
| --- | --- |
| `steps/` | The pipeline, one file per step |
| `experiments/` | Damaged test data and comparison with other methods |
| `notebooks/` | Run the steps and show results |
| `tests/` | Automatic checks of the code |
| `data/` | Downloaded files, not in git |
| `results/` | Profiles, reports, tables and figures |
