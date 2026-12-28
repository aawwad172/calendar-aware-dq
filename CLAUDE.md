# NYC taxi data quality validator

Checks each monthly NYC yellow taxi file and decides ACCEPT, WARN or QUARANTINE.
It summarises a month as about 50 numbers and compares them with recent months and with the same month last year.
The full design is in `PLAN.md`; deviations are in `DECISIONS.md`.

## Commands
- Set up: `pyenv install -s && ~/.pyenv/versions/$(cat .python-version)/bin/python -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Test: `.venv/bin/pytest`
- Download data: `.venv/bin/python -m steps.s1_load`
- Notebooks and quick mode: not built yet (stages 3 and 4)

Python comes from pyenv (`.python-version`). Never install Python globally.

## Files
- `config.yaml` all settings
- `metrics.yaml` each profile metric: kind, scored or not
- `registry.yaml` known changes, read by the detector
- `events.yaml` real-event labels, read only by the evaluation
- `steps/s1_load.py` download files, write `data/manifest.csv`, enforce the 2026 lock
- `tests/` pytest tests, no internet needed

Planned files are listed in `PLAN.md` section 2.

## Rules that must never be broken
- No look-ahead: scoring month `t` may only see months before `t`.
- 2026 is locked: never read `data/holdout/`, not even the schema, unless Ahmad asks.
- Never edit files in `data/raw/`.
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
- Done: stage 0 and stage 1
- Next: stage 2 (`s2_schema.py`, `s3_profile.py`, Check A)
