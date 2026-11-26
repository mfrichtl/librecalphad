"""Diamond Cp selection, numerical fitting, and fit-only persistence."""

from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest


DRIVER = (Path(__file__).resolve().parents[1] / "databases" / "LC-steels_validation"
          / "C" / "C-fit-diamond.py")


def invoke(datasets, output):
    return subprocess.run(
        [sys.executable, "-B", str(DRIVER), "--datasets", str(datasets),
         "--output-dir", str(output), "--model", "acoustic-einstein"],
        capture_output=True, text=True, check=False,
    )


def _synthetic(temperatures, reference="synthetic A"):
    def cp(t):
        x = t / 1000.
        acoustic = (x / math.hypot(x, .4)) ** 3

        def einstein(theta):
            y = theta / x
            return y * y * math.exp(-y) / math.expm1(-y) ** 2

        return 24.943416 * (.5 * acoustic + .5 * (
            .15 * einstein(.7) + .85 * einstein(1.4)
        ) + .07 * x**4 / (1 + x**3))

    return {
        "components": ["C"], "phases": ["DIAMOND_A4"], "output": "CPM",
        "solver": {"mode": "manual", "sublattice_configurations": [["C"]],
                   "sublattice_site_ratios": [1]},
        "conditions": {"P": 101325, "T": temperatures},
        "values": [[[cp(t)] for t in temperatures]], "reference": reference,
    }


def test_diamond_fit_uses_active_single_endmember_rows_without_deduplication(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    first = _synthetic([10, 30, 50, 75, 100, 150, 225, 300])
    second = _synthetic([300, 400, 500, 600, 800, 1000, 1200], "synthetic B")
    ignored = _synthetic([1800, 1900])
    for name, data in {
        "first.json": first, "second.json": second,
        "disabled.json": {**ignored, "disabled": True},
        "dh.json": {**ignored, "output": "DH"},
        "graphite.json": {**ignored, "phases": ["GRAPHITE_A9"]},
    }.items():
        (datasets / name).write_text(json.dumps(data))
    initial = {p.name: p.read_bytes() for p in datasets.iterdir()}
    output = tmp_path / "candidate"
    result = invoke(datasets, output)
    assert result.returncode == 0, result.stderr
    saved = json.loads((output / "candidate.json").read_text())
    assert saved["outcome"] == "converged"
    assert saved["coefficients"]["symbolic"] == pytest.approx(
        {"a": .4, "b": .7, "c": 1.4, "v": .15, "w": .5, "k": .07}, rel=1e-5,
    )
    assert saved["provenance"]["caller"]["sources"] == [
        {"dataset": name, "sha256": sha256(initial[name]).hexdigest()}
        for name in ("first.json", "second.json")
    ]
    rows = saved["provenance"]["evaluation"]
    assert rows["temperature"] == first["conditions"]["T"] + second["conditions"]["T"]
    assert rows["synthetic_points"] == 0
    assert saved["predictions"] == pytest.approx(rows["observed_Cp"])
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["assessment_status"] == "unapproved"
    assert not (output / ".incomplete").exists()
    for name, details in manifest["files"].items():
        assert sha256((output / name).read_bytes()).hexdigest() == details["sha256"]
    html = (output / "report.html").read_text()
    assert html.count("data:image/png;base64,") == 3
    assert initial == {p.name: p.read_bytes() for p in datasets.iterdir()}


@pytest.mark.parametrize("bad,message", [
    ({"conditions": {"P": 100000, "T": [10, 100]}}, "101325 Pa"),
    ({"solver": {"mode": "manual", "sublattice_configurations": [["C"]],
                 "sublattice_site_ratios": [2]}}, "one unit site"),
    ({"values": [[.1, .2]]}, "CPM values of shape"),
    ({"disabled": "false"}, "disabled must be a boolean"),
])
def test_diamond_rejects_malformed_rows_without_writing(tmp_path, bad, message):
    (tmp_path / "diamond.json").write_text(json.dumps({**_synthetic([10, 100]), **bad}))
    output = tmp_path / "output"
    result = invoke(tmp_path, output)
    assert result.returncode == 2
    assert message in result.stderr
    assert not output.exists()
