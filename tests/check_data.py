"""Compare the downloaded files with the ones behind our results. python -m tests.check_data"""

import sys

import pandas as pd

from steps.s1_load import ROOT, load_config, sha256_of


def main() -> int:
    """Checksums of the files in data/raw/ against results/tables/data_manifest.csv."""
    listed = pd.read_csv(ROOT / load_config()["paths"]["tables"] / "data_manifest.csv")
    bad = [r.file for r in listed.itertuples()
           if not (ROOT / r.file).exists() or sha256_of(ROOT / r.file) != r.sha256]
    print("\n".join(f"missing or different: {name}" for name in bad) or f"all {len(listed)} files are the same")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
