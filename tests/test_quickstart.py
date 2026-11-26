"""The quickstart: the paper's Roman reference-only case, with all its exposures, on a CPU.

The example runs as a user runs it (``python examples/run_example.py roman_reference_only``, which
uses the CPU and a 128 x 128 tile by default) and must give the supernova's flux, its error and the
retention of a reference run (``examples/data/roman_reference_only/expected.json``,
``cpu_128_reference``). The data are a download (see ``examples/README.md``); without them the test
is skipped.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data" / "roman_reference_only"


@pytest.mark.skipif(not (DATA / "config.json").is_file(),
                    reason="the roman_reference_only example data are not in examples/data/")
def test_quickstart_measures_the_paper_supernova_on_a_cpu(tmp_path):
    pytest.importorskip("finufft")
    reference = json.loads((DATA / "expected.json").read_text())["cpu_128_reference"]
    out = tmp_path / "quickstart"
    run = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "run_example.py"), "roman_reference_only",
         "--backend", "cpu", "--out", str(out)],
        capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    result = json.loads((out / "example_result.json").read_text())["result"]
    assert result["fit_converged"]
    assert result["tile_size"] == reference["tile_size"]
    sigma = reference["flux_error_jy"]
    shift = abs(result["flux_jy"] - reference["flux_jy"]) / sigma
    assert shift <= reference["flux_tolerance_sigma"]
    assert abs(result["flux_error_jy"] / sigma - 1.0) <= reference["error_tolerance_relative"]
    assert abs(result["retention"] - reference["retention"]) <= reference["retention_tolerance"]
