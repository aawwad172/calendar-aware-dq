# Decisions and deviations from PLAN.md

| Date | Stage | What | Why |
| --- | --- | --- | --- |
| 2026-12-28 | 0 | This folder is the project root; there is no inner `taxi-dq/` folder. | `PLAN.md` and `.git` were already here. |
| 2026-12-28 | 0 | Python 3.13.15 comes from pyenv, chosen by `.python-version`. | Ahmad asked for no global Python install. |
| 2026-12-28 | 0 | Newest package versions are pinned. Some are newer than the prototype's. | The plan gives the prototype versions as information, not as a requirement. |
| 2026-12-28 | 0 | Added `pytest.ini`. | Lets tests import `steps` without changing paths in code. |
