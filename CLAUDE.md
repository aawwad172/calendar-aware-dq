# NYC taxi data quality validator

Checks each monthly NYC yellow taxi file and decides ACCEPT, WARN or QUARANTINE.
It summarises a month as about 50 numbers and compares them with recent months and with the same month last year.
The full design is in `PLAN.md`; deviations are in `DECISIONS.md`.

## Commands
- Set up: `pyenv install -s && ~/.pyenv/versions/$(cat .python-version)/bin/python -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Test: `.venv/bin/pytest`
- Download data: `.venv/bin/python -m steps.s1_load`
- Build profiles: `.venv/bin/python -m steps.s3_profile` (delete `results/profiles/*.json` first if the profile code changed)
- Score and report: `.venv/bin/python -m steps.pipeline`
- Notebook 1: `.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/1_pipeline.ipynb`
- Damaged copies: `.venv/bin/python -m experiments.corrupt` (840 copies, cached; add `--quick` for a few)
- Prophet forecasts: `.venv/bin/python -m experiments.baseline_prophet` (cached)
- Tune and compare all methods on 2024: `.venv/bin/python -m experiments.evaluate` (about 1 minute; add `--quick` for 3 months, 5 scenarios)
- Check C: `.venv/bin/python -m tests.save_results test_check_c check_c`
- 2025 test: `.venv/bin/python -m experiments.final_test`, then `experiments.ablation`, `experiments.persistent`, `experiments.runtime` (run alone), `experiments.figures`, `experiments.readme_tables`
- Facts about the data: `.venv/bin/python -m experiments.dataset_tables`; compare downloads with ours: `.venv/bin/python -m tests.check_data`
- Demo: `.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/demo.ipynb`, then `--to html` (all notebooks use the kernel `taxi-dq`, see README "Install")
- Check D (fresh environment, both notebooks): `.venv/bin/python -m tests.check_d`

Python comes from pyenv (`.python-version`). Never install Python globally.

## Files
- `config.yaml` all settings
- `metrics.yaml` each profile metric: kind, scored or not
- `registry.yaml` known changes, read by the detector
- `events.yaml` real-event labels, read only by the evaluation
- `steps/s1_load.py` download files, write `data/manifest.csv`, enforce the 2026 lock
- `steps/s2_schema.py` column check against 2023, registry loading
- `steps/s3_profile.py` one month to one row of numbers, cached in `results/profiles/`
- `steps/s4_score.py` rolling and seasonal comparison, month score
- `steps/s5_decide.py` decision, and which months enter the history
- `steps/s6_report.py` JSON and Markdown report per month
- `steps/pipeline.py` all steps in time order
- `experiments/corrupt.py` damage a month in memory, cache only its profile
- `experiments/evaluate.py` scores, tunes and compares every method
- `experiments/baseline_rules.py` (rules in `baseline_rules.yaml`), `baseline_knn.py` (B1 and B1-yoy), `baseline_avh.py`, `baseline_prophet.py`
- `experiments/final_test.py` main 2025 tables; `ablation.py`, `persistent.py`, `runtime.py`
- `experiments/figures.py` four figures; `readme_tables.py` fills the README blocks
- `experiments/freeze.py` write `frozen_settings.yaml` once; `--add NAME` adds a new method only
- `experiments/dataset_tables.py` facts about the data and monthly shares used in the paper
- `experiments/questions_2024.py` answers three questions about the 2024 data
- `notebooks/1_pipeline.ipynb` runs the pipeline; `notebooks/2_experiments.ipynb` runs the experiments
- `notebooks/demo.ipynb` live presentation, backup in `demo.html`; its helpers are in `experiments/demo.py`, which writes no file
- `tests/` pytest tests, no internet needed

Planned files are listed in `PLAN.md` section 2.

## Rules that must never be broken
- No look-ahead: scoring month `t` may only see months before `t`.
- 2026 is locked: never read `data/holdout/`, not even the schema, unless Ahmad asks.
- 2025 has been scored. Change no setting, metric, rule or method because of it.
- Never edit files in `data/raw/`.
- Describe `total_mismatch` as "total differs from the sum of its parts", never as an error.
- Tune on 2024 only. Never edit `results/tables/frozen_settings.yaml`. Do not retune after seeing 2025.
- Do not change a baseline because it does better or worse than ours. Label B2 "simplified".
- No hand-typed numbers: every reported number comes from code and is saved in `results/tables/`. Name the file next to it.
- The detector (`steps/`) never reads `events.yaml`.
- Every method gets the same inputs.
- If a check fails, stop and explain. Do not bend code to make it pass.
- Stop after each stage until Ahmad says continue.

## Style
Small plain functions, type hints, short docstrings, settings in YAML, no logic in notebooks, no classes.
Never name a file `profile.py`.

## Status
- Done: stages 0 to 6. Settings are frozen in commit b3c62bd.
- Next: stage 7 (2026, once), only when Ahmad asks
