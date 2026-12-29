"""Check D: run both notebooks in a fresh environment and compare all results. python -m tests.check_d"""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import pandas as pd

from experiments.readme_tables import filled
from steps.s1_load import ROOT, load_config

NOTEBOOKS = ("1_pipeline", "2_experiments")


def fingerprints() -> dict[str, str]:
    """Checksum of every result file except the run times, which are measured separately."""
    files = [p for folder in ("tables", "figures", "reports") for p in (ROOT / "results" / folder).glob("*.*")
             if p.name not in ("runtime.csv", "check_d.csv") and p.suffix != ".pdf"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def main() -> int:
    before, rows = fingerprints(), []
    with tempfile.TemporaryDirectory() as folder:
        python = Path(folder) / "venv" / "bin" / "python"
        subprocess.run([sys.executable, "-m", "venv", str(python.parent.parent)], check=True)
        subprocess.run([python, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")], check=True)
        running = {name: subprocess.Popen([python, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                                           # The fresh environment, not the registered taxi-dq kernel
                                           "--ExecutePreprocessor.kernel_name=python3",
                                           "--inplace", str(ROOT / "notebooks" / f"{name}.ipynb")],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                   for name in NOTEBOOKS}
        for name, process in running.items():
            output = process.communicate()[0]
            cells = [c for c in nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", 4).cells if c.cell_type == "code"]
            passed = process.returncode == 0 and all(c.execution_count for c in cells)
            rows.append((f"notebook {name} runs in a fresh environment", passed, f"{len(cells)} cells"))
            if not passed:
                print(output[-3000:])
    after = fingerprints()
    changed = sorted(k for k in before | after if before.get(k) != after.get(k))
    rows.append(("tables, reports and figures are identical after the rerun", not changed,
                 ", ".join(changed) or f"{len(after)} files"))
    readme = (ROOT / "README.md").read_text()
    rows.append(("README result blocks match results/tables", filled(readme) == readme, "5 blocks"))
    holdout = ROOT / load_config()["paths"]["holdout"]
    count = sum(p.is_file() for p in holdout.iterdir()) if holdout.exists() else 0
    rows.append(("no 2026 file was downloaded or opened", count == 0, f"{count} files"))
    table = pd.DataFrame(rows, columns=["check", "passed", "detail"])
    table.to_csv(ROOT / load_config()["paths"]["tables"] / "check_d.csv", index=False)
    print(table.to_string())
    return int(not table["passed"].all())


if __name__ == "__main__":
    sys.exit(main())
