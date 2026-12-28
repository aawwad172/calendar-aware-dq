"""Run the tests of one check and save each result: python -m tests.save_results test_check_c check_c"""

import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from steps.s1_load import ROOT, load_config

if __name__ == "__main__":
    source, target = sys.argv[1:]
    with tempfile.TemporaryDirectory() as folder:
        xml = Path(folder) / "result.xml"
        code = pytest.main(["-q", f"--junitxml={xml}", str(ROOT / "tests" / f"{source}.py")])
        rows = [{"test": case.get("name"), "seconds": float(case.get("time")),
                 "result": {"failure": "failed", "error": "failed", "skipped": "skipped"}.get(
                     case[0].tag if len(case) else "", "passed")}
                for case in ET.parse(xml).iter("testcase")]
    pd.DataFrame(rows).to_csv(ROOT / load_config()["paths"]["tables"] / f"{target}.csv", index=False)
    sys.exit(code)
