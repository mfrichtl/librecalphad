"""Graphite-only calibration entry point and source protections."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


DRIVER = (Path(__file__).resolve().parents[1] / "databases" / "LC-steels_validation"
          / "C" / "C-review-graphite.py")


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-B", str(DRIVER), *map(str, args)],
        capture_output=True, text=True, check=False,
    )


@pytest.mark.parametrize("extra,message", [
    ((), "--trusted-inputs is required"),
    (("--trusted-inputs", "--datasets", "override"), "only the baseline's frozen inputs"),
    (("--trusted-inputs", "--refstates", "override"), "only the baseline's frozen inputs"),
])
def test_calibration_requires_trusted_frozen_inputs(tmp_path, extra, message):
    output = tmp_path / "output"
    result = invoke("--calibrate-enthalpy-reference", tmp_path / "missing",
                    "--output-dir", output, *extra)
    assert result.returncode == 2
    assert message in result.stderr
    assert not output.exists()


def test_calibration_refuses_tampered_baseline_before_writing(tmp_path):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    initial = b'{"baseline": true}'
    name = "source-rows.json"
    (baseline / name).write_bytes(b'{"baseline": false}')
    (baseline / "manifest.json").write_text(json.dumps({
        "completion_status": "complete",
        "files": {name: {"sha256": hashlib.sha256(initial).hexdigest()}},
    }))
    output = tmp_path / "output"
    result = invoke("--calibrate-enthalpy-reference", baseline,
                    "--output-dir", output, "--trusted-inputs")
    assert result.returncode != 0
    assert f"Bundle hash/path verification failed: {name}" in result.stderr
    assert not output.exists()
