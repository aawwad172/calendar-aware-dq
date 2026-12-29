# Calendar-aware data quality check for NYC taxi data

New York City publishes one file of yellow taxi trips per month. A file can be **damaged**: missing days, wrong units, empty values. It can also look strange for a **genuine** reason: a holiday, or a new city fee. This project tells the two apart. That matters because a damaged file quietly spoils every report built on it, while too many false alarms teach people to ignore the check.

## How it works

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

1. Summarise millions of trips as about 50 numbers, the month's **profile**.
2. Compare each number with recent months, and with the same month last year.
3. A number is suspicious only if **both** comparisons say so. A December that is unlike autumn but like last December is fine.
4. The worst number decides: **ACCEPT**, **WARN** or **QUARANTINE**.

No model is trained. The method uses medians.

### A worked example with real numbers

<!-- begin:example -->
In 2024-03, **11.90%** of trips had no passenger count.

1. **Recent months.** The last 3 months had 5.33%, 4.73%, 6.17%. The median, the middle value, is 5.33%.
2. **Usual movement.** Over the last 6 months, the typical distance from the median (the MAD) was 0.466%. Multiplied by 1.4826, plus a small floor of 0.1%, that gives 0.791%.
3. **Rolling score.** (11.90% - 5.33%) / 0.791% = **8.3**.
4. **Last year.** The same month one year earlier had 2.57%, so last year does not explain the jump either.
5. **Decision.** The smaller of the two scores is **8.3**. It is above 4, so the month gets **QUARANTINE**. The file was genuine, so this is a false alarm: a person would check it and release it.
<!-- end:example -->

## Words used here

| Word | Meaning |
| --- | --- |
| Profile | One row of numbers that describes a month, such as trips per day or the share of empty fares |
| Median | The middle value after sorting. One extreme value hardly moves it |
| MAD | Median absolute deviation: the typical distance from the median |
| Score | How many "usual movements" a number is away from what was expected. Higher is stranger |
| Rolling reference | What recent months suggest |
| Seasonal reference | What the same month last year suggests, adjusted for growth since then |
| Registry | A dated list of known changes, such as a new fee. They can cause a warning but not a quarantine |
| Precision | Of the months we flagged, how many were really damaged |
| Recall | Of the damaged months, how many we flagged |
| F1 | One number that combines precision and recall. 1 is perfect |
| Paired F1 | For each kind of damage, F1 on 12 damaged and 12 good months, then averaged |
| Average precision | How well the scores rank damaged months above good ones. It needs no threshold |

## Install

You need a Mac or Linux computer, about 3 GB of free disk space, and [pyenv](https://github.com/pyenv/pyenv), a tool that keeps separate Python versions side by side. Run from this folder:

```bash
pyenv install -s                 # the version in .python-version, if missing
~/.pyenv/versions/$(cat .python-version)/bin/python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name taxi-dq --display-name "Python (taxi-dq)"
```

The last line makes this environment available to the notebooks under the name "Python (taxi-dq)".

## Run

| Step | Command | Time |
| --- | --- | --- |
| Download 48 monthly files | `.venv/bin/python -m steps.s1_load` | about 10 minutes |
| Build the profiles | `.venv/bin/python -m steps.s3_profile` | about 1 minute |
| Score and report each month | `.venv/bin/python -m steps.pipeline` | seconds |
| Run the tests | `.venv/bin/pytest` | under 1 minute |

The tests of the experiment need the downloaded files and the damaged copies below. Each month gets a report in `results/reports/`. To see every step with its output, open `notebooks/1_pipeline.ipynb` with `.venv/bin/jupyter lab`.

## Reproduce the results

The settings are already chosen and stored in `results/tables/frozen_settings.yaml`. No step below changes them. Run the commands from this folder, in this order, after the install.

**1. Get the data and check it.** The second command compares your files with ours by checksum, a fingerprint of a file. If the city has replaced a file since, it is named here and your numbers can differ.

```bash
.venv/bin/python -m steps.s1_load
.venv/bin/python -m tests.check_data
```

**2. Remove the stored results of slow steps.** The repository includes them, and the code reuses what it finds. Skip this step for a quick rerun. Do it to rebuild everything from the raw files.

```bash
find results/profiles -name '*.json' -delete
```

**3. Rebuild everything.**

```bash
.venv/bin/python -m steps.s3_profile               # one row of numbers per month
.venv/bin/python -m steps.pipeline                 # a decision and a report per month
.venv/bin/python -m experiments.corrupt            # 840 damaged copies, the slowest step
.venv/bin/python -m experiments.baseline_prophet   # forecasts for the Prophet baseline
.venv/bin/python -m experiments.evaluate           # tune every method on 2024
.venv/bin/python -m experiments.final_test         # main table: every method on 2025
.venv/bin/python -m experiments.ablation
.venv/bin/python -m experiments.persistent
.venv/bin/python -m experiments.questions_2024
.venv/bin/python -m experiments.dataset_tables     # facts about the data
.venv/bin/python -m experiments.figures
.venv/bin/python -m experiments.readme_tables      # fills the tables below
```

**4. Compare with our results.** This lists every table, report and README number that changed. No output means all are the same.

```bash
git status --short README.md results/tables results/reports
```

The main table is `results/tables/main_comparison.csv`. Step 3 has taken from about 15 minutes to 3 hours on the same laptop, so keep the computer awake and plugged in. The download comes on top. On another kind of computer the last digits of the Prophet numbers may differ.

Optional: `.venv/bin/python -m experiments.runtime` measures run times. It works only on a Mac, should run alone, and replaces our times with yours. `notebooks/2_experiments.ipynb` shows the experiments with their output. `.venv/bin/python -m tests.check_d` runs both notebooks in a fresh environment.

**How the test is kept fair.** Good months are real files. Damaged months are copies that we damaged in 35 ways, for example by emptying 10% of the fares. Every method was tuned on 2024 with the same rule. The settings were then frozen in `results/tables/frozen_settings.yaml` before any 2025 month was scored.

## Live demo

`notebooks/demo.ipynb` tells the whole story in 11 short sections. It runs in under a minute, and you can damage a month yourself in section 6. It needs the downloaded files, uses the frozen settings and writes no result file.

1. Install the Python and Jupyter extensions of VS Code. It suggests them when you open this folder.
2. Open this **folder** in VS Code, then open `notebooks/demo.ipynb`.
3. At the top right, check that the kernel is **Python (taxi-dq)**. If not, click it and choose *Jupyter Kernel*, then *Python (taxi-dq)*.
4. Run the first cell. It must print `READY`.

`notebooks/demo.html` is a saved copy with all outputs. It opens in any browser, without internet or Python.

## Results on 2025

"Reviews" are good months that a person has to look at. Our method also counts its warnings. The other methods have no warning level.

<!-- begin:main -->
| Method | Paired F1 | 95% range | False alarms | Reviews | Average precision |
| --- | --- | --- | --- | --- | --- |
| Ours, starting settings | 0.712 | 0.692 to 0.722 | 5 of 12 | 9 of 12 | 0.846 |
| Ours | 0.733 | 0.699 to 0.759 | 5 of 12 | 9 of 12 | 0.827 |
| Ours, no registry | 0.667 | 0.667 to 0.667 | 12 of 12 | 12 of 12 | 0.500 |
| Ours, registry for columns only | 0.720 | 0.690 to 0.745 | 6 of 12 | 9 of 12 | 0.825 |
| Ours, old rule | 0.748 | 0.717 to 0.769 | 4 of 12 | 10 of 12 | 0.822 |
| B0 static rules, starting settings | 0.667 | 0.667 to 0.667 | 12 of 12 | 12 of 12 | 0.718 |
| B0 static rules | 0.667 | 0.667 to 0.667 | 12 of 12 | 12 of 12 | 0.709 |
| B1 k-NN, starting settings | 0.541 | 0.392 to 0.607 | 3 of 12 | 3 of 12 | 0.675 |
| B1 k-NN | 0.627 | 0.565 to 0.653 | 6 of 12 | 6 of 12 | 0.675 |
| B1-yoy (extra), starting settings | 0.685 | 0.671 to 0.695 | 8 of 12 | 8 of 12 | 0.792 |
| B1-yoy (extra) | 0.675 | 0.667 to 0.691 | 11 of 12 | 11 of 12 | 0.792 |
| B2 AVH (simplified), starting settings | 0.531 | 0.504 to 0.551 | 0 of 12 | 0 of 12 | 0.869 |
| B2 AVH (simplified) | 0.723 | 0.693 to 0.752 | 6 of 12 | 6 of 12 | 0.849 |
| B3 Prophet, starting settings | 0.667 | 0.667 to 0.667 | 12 of 12 | 12 of 12 | 0.831 |
| B3 Prophet | 0.721 | 0.686 to 0.760 | 7 of 12 | 7 of 12 | 0.855 |
<!-- end:main -->

<!-- begin:findings -->
- Our method has a paired F1 of 0.733. Flagging everything would score 0.667.
- **Ours, old rule** has a higher paired F1 (0.748).
- **Higher average precision than ours** (0.827): Ours, starting settings (0.846), B2 AVH (simplified), starting settings (0.869), B2 AVH (simplified) (0.849), B3 Prophet, starting settings (0.831), B3 Prophet (0.855).
- The difference in paired F1 is **too small to be sure** against: B2 AVH (simplified), B3 Prophet.
- Ours is clearly better than: B0 static rules, B1 k-NN, B1-yoy (extra).
<!-- end:findings -->

Files: `main_comparison.csv`, `uncertainty_2025.csv`, `recall_by_corruption.csv` and `flagged_genuine_2025.csv` in `results/tables/`.

![Paired F1 and false alarms per method](results/figures/fig2_methods.png)

### What each part of our method adds

<!-- begin:ablation -->
| Variant | Paired F1 | False alarms | Alerts (WARN or QUARANTINE) | Average precision |
| --- | --- | --- | --- | --- |
| full method | 0.733 | 5 | 9 | 0.827 |
| rolling only | 0.716 | 7 | 11 | 0.806 |
| seasonal only | 0.706 | 8 | 10 | 0.833 |
| no registry | 0.667 | 12 | 12 | 0.500 |
| registry for columns only | 0.720 | 6 | 9 | 0.825 |
| k_spread 3 | 0.745 | 4 | 11 | 0.839 |
| k_spread 12 | 0.719 | 5 | 9 | 0.846 |
| policy auto_warn | 0.667 | 12 | 12 | 0.746 |
| policy never | 0.667 | 12 | 12 | 0.746 |
| either comparison warns | 0.733 | 5 | 11 | 0.827 |
<!-- end:ablation -->

File: `results/tables/ablation.csv`.

### Seconds per month

<!-- begin:runtime -->
| Task | Seconds |
| --- | --- |
| profile one month | 1.1 |
| score one month: ours | 0.9 |
| score one month: B0 rules | 0.6 |
| score one month: B1 knn | 0.5 |
| score one month: B2 avh simplified | 0.5 |
| score one month: B3 prophet | 9.5 |
| score one month: B1 yoy | 0.6 |
<!-- end:runtime -->

Scoring times include reading the history and use no stored results. Files: `runtime.csv` and `environment.txt` in `results/tables/`.

## Known limits

- **Few good months.** The test has only 12 good months, so small differences between methods mean little.
- **2025 changed for real.** The share of negative fares rose and a new vendor (VendorID 7) kept growing. Most methods flag these genuine changes.
- **The registry is needed.** Without it, the new 2025 fee column makes our method quarantine every month.
- **Some damage is missed.** Small shares of wrong units or swapped codes, and times shifted by one hour, often stay below normal movement.
- **A level change can be counted twice.** If prices rose between the months compared last year, the seasonal reference expects the rise again.
- **The persistent error test says little about wrong units.** The growth of VendorID 7 makes the methods flag those months even without damage. See the control rows (`genuine`) in `persistent.csv`.
- **The rule for choosing settings was changed once**, after our 2024 results were seen and before any baseline was built. The first rule's settings are reported as "old rule".
- **B1-yoy is an extra method of our own**, not a published baseline. It was added after the 2024 results of the other methods were seen. B2 is a simplified version of its paper.
- **A total that differs from the sum of its parts is common** in this data. It is not treated as an error.
- **2026 is untouched.** It is reserved for one final run.

## Folders

| Path | Contents |
| --- | --- |
| `steps/` | The pipeline, one file per step |
| `experiments/` | Damaged copies, other methods, evaluation, figures |
| `notebooks/` | Run everything and show the results. `demo.ipynb` is for a live presentation |
| `tests/` | Automatic checks |
| `config.yaml`, `metrics.yaml`, `registry.yaml` | Settings, list of metrics, known changes |
| `events.yaml` | Months with real events, used only to judge results |
| `results/` | Profiles, reports, tables and figures |
| `data/` | Downloaded files, not in git. Checksums are in `results/tables/data_manifest.csv` |
| `PLAN.md`, `DECISIONS.md` | The design, and every change to it with its reason |

`CLAUDE.md` and `PLAN.md` show how AI was used in this project.

## Licence

Our code is under the MIT licence, see `LICENSE`. The licence covers our code only. The taxi data belongs to its source, the New York City Taxi and Limousine Commission, and is not included here.
