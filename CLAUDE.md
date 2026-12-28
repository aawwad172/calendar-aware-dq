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
- Notebook 2 and quick mode: not built yet (stages 4 and 6)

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
- `notebooks/1_pipeline.ipynb` runs the pipeline and shows results
- `tests/` pytest tests, no internet needed

Planned files are listed in `PLAN.md` section 2.

## Rules that must never be broken
- No look-ahead: scoring month `t` may only see months before `t`.
- 2026 is locked: never read `data/holdout/`, not even the schema, unless Ahmad asks.
- 2025 may not be scored until the settings are frozen (`last_scored_month` in `config.yaml`).
- Never edit files in `data/raw/`.
- Describe `total_mismatch` as "total differs from the sum of its parts", never as an error.
- Tune on 2024 only. Do not retune after seeing 2025.
- No hand-typed numbers: every result comes from code that ran.
- The detector (`steps/`) never reads `events.yaml`.
- Every method gets the same inputs.
- If a check fails, stop and explain. Do not bend code to make it pass.
- Stop after each stage until Ahmad says continue.

## Style
Small plain functions, type hints, short docstrings, settings in YAML, no logic in notebooks, no classes.
Never name a file `profile.py`.

## Status
- Done: stages 0 to 3
- Next: stage 4 (`corrupt.py`, `evaluate.py`, tune our method on 2024, Check C)
