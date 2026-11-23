"""Disposable plugin generation with isolated unary fixtures, never live inputs."""

import base64
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
from pycalphad import Database, variables as v

from libreCalphad.fitting import fit_heat_capacity_candidate, save_candidate
from libreCalphad.fitting.thermochemical import load_unary_thermochemical_data
from libreCalphad.fitting.unary_trial import (
    _require_candidate_target, run_unary_thermochemical_trial,
)


PLUGIN = '''from pathlib import Path
import json
import symengine as se
from pycalphad import variables as v
from libreCalphad.models.energy import create_espei_custom_refstate_stable
registry = json.loads(Path(__file__).with_name("LCRefstates.json").read_text())
LCRefStateSER = json.loads(Path(__file__).with_name("LCSERparams.json").read_text())
LCRefStateStable = {}
LCRefState = {}
for key, value in registry.items():
    if "-" not in key:
        LCRefStateStable[key] = create_espei_custom_refstate_stable(value)
    else:
        element, phase = key.split("-", 1)
        LCRefState[element, phase] = (se.Piecewise(
            (se.Symbol(value), se.And(v.T > 0, v.T < 10000)), (0, True)
        ) if isinstance(value, str) else create_espei_custom_refstate_stable(value))
'''


@pytest.fixture
def trial(tmp_path, request):
    inputs = tmp_path / "sources"
    inputs.mkdir()
    models = {"BCC_A2": {"einstein": {"theta": [300., "fix"]},
                          "offset": {"HM": [10., "fix"], "SM": [2., "fix"]}}}
    models_file = inputs / "models.json"
    models_file.write_text(json.dumps(models))
    registry = inputs / "LCRefstates.json"
    registry.write_text(json.dumps({"FE": {"offset": {"HM": [999.]}},
                                    "FE-BCC_A2": "STALE",
                                    "FE-FCC_A1": {"offset": {"HM": [321.]}}}))
    ser = inputs / "LCSERparams.json"
    ser.write_text(json.dumps({"FE": {"phase": "BCC_A2", "mass": 55.845,
                                     "H298": 0., "S298": 27.28}}))
    plugin = inputs / "refstate.py"
    plugin.write_text(PLUGIN)
    seed = inputs / "seed.xml"
    dbf = Database()
    dbf.elements.update(["FE", "VA"])
    dbf.species.update([v.Species("FE"), v.Species("VA")])
    dbf.add_phase("BCC_A2", {}, [1, 3])
    dbf.add_phase_constituents("BCC_A2", [["FE"], ["VA"]])
    dbf.add_parameter("G", "BCC_A2", [["FE"], ["VA"]], 0, 777)
    dbf.add_phase("FCC_A1", {}, [1, 1])
    dbf.add_phase_constituents("FCC_A1", [["FE"], ["VA"]])
    dbf.add_parameter("G", "FCC_A1", [["FE"], ["VA"]], 0, 123)
    dbf.symbols["GHSERFE"] = 999
    dbf.refstates["FE"] = {"phase": "BCC_A2", "mass": 55.845,
                           "H298": 7., "S298": 8.}
    dbf.to_file(seed)
    datasets = inputs / "datasets"
    datasets.mkdir()

    def dataset(output, temperatures, values, **extra):
        return {"phases": ["BCC_A2"], "components": ["FE", "VA"],
                "output": output, "reference": "fixture",
                "solver": {"mode": "manual", "sublattice_site_ratios": [1, 3],
                           "sublattice_configurations": [["FE", "VA"]]},
                "conditions": {"T": temperatures, "P": 101325},
                "values": [[[value] for value in values]], **extra}

    records = [dataset("CPM", [0., 300., 600.], [0., 20., 23.]),
               dataset("GM", [300.], [-10000.]),
               dataset("SM", [300.], [50.]),
               dataset("DH", [300., 600.], [45., 9000.]),
               dataset("DS", [300., 600.], [0.1, 25.])]
    for i, record in enumerate(records):
        (datasets / f"{i}.json").write_text(json.dumps(record))
    (datasets / "disabled.json").write_text(json.dumps(
        dataset("HM", [300.], [0], disabled=True)))
    (datasets / "interphase.json").write_text(json.dumps(
        dataset("DH-BCC_A2-FCC_A1", [1184.], [900.], phases=["BCC_A2", "FCC_A1"])))
    candidate_target = {"phase": "BCC_A2", "constituent_array": [["FE"], ["VA"]]}
    selected = getattr(request, "param", None) == "selection_record"
    candidate = fit_heat_capacity_candidate(
        [records[0]], models["BCC_A2"], normalization_basis="fixture basis",
        provenance={"arm": "nelder_mead_scaled"} if selected else {"target": candidate_target},
    )
    if selected:
        provenance = candidate.to_dict()["provenance"]
        provenance["selection_record"] = {
            "target": {**candidate_target, "site_ratios": [1, 3]},
        }
        candidate = replace(candidate, provenance=provenance)
    bundle = tmp_path / "candidate"
    save_candidate(candidate, bundle)
    config = {
        "candidate_directory": str(bundle), "models_file": str(models_file),
        "registry_file": str(registry), "ser_file": str(ser),
        "seed_database": str(seed), "plugin_source": str(plugin),
        "datasets_directory": str(datasets),
        "target": {"element": "FE", "phase": "BCC_A2", "components": ["FE", "VA"],
                   "configuration": ["FE", "VA"], "site_ratios": [1, 3],
                   "stable_symbol": "GHSERFE"},
        "scales": {"GM": 1000., "HM": 1000., "SM": 1., "DH": 1000., "DS": 1.},
        "review_reason": "isolated test", "reference_convention": "fixture fixed zero",
        "normalization_basis": "fixture per mole atoms",
        "increment_reference_temperature": 298.15, "trusted_inputs": True,
        "grid": [1., 298.15, 300., 600., 1000.], "pressure": 101325.,
    }
    return config, tmp_path / "trial", dataset, inputs


@pytest.mark.parametrize("trial", ["caller", "selection_record"], indirect=True)
def test_real_fresh_process_trial_calibrates_and_preserves_all_inputs(
    trial, monkeypatch
):
    monkeypatch.setenv("PYTHONWARNINGS", "error")
    config, output, _, sources = trial
    original = {p: p.read_bytes() for p in sources.rglob("*") if p.is_file()}
    original.update({p: p.read_bytes()
                     for p in Path(config["candidate_directory"]).rglob("*") if p.is_file()})
    result = run_unary_thermochemical_trial(config, output)
    assert result["offset_status"] == "determined"
    assert result["offsets"]["rank"] == 2
    assert result["candidate_outcome"] == "not_optimized"
    assert result["correction_verification"]["max_absolute_Cp_change"] < 1e-8
    assert all(value < 1e-7 for value in result["correction_verification"][
        "max_absolute_affine_transfer_error_by_output"].values())
    assert all(value["max_absolute_difference"] < 1e-8
               for value in result["baseline_roundtrip_by_output"].values())
    fit = json.loads((output / "offset-fit.json").read_text())
    assert fit["by_output"]["GM"]["after"]["rmse"] < 1e-7
    assert fit["by_output"]["SM"]["after"]["rmse"] < 1e-8
    for prop in ("DH", "DS"):
        assert fit["by_output"][prop]["before"] == fit["by_output"][prop]["after"]
    baseline = json.loads((output / "baseline/evaluation.json").read_text())
    assert baseline["generation"]["seed_SER"]["H298"] == 7
    assert baseline["generation"]["plugin_SER"]["H298"] == 0
    assert baseline["generation"]["removed_target_G_records"] == 1
    assert baseline["rows"][0]["predicted"] is None  # T=0 remains explicitly unchecked
    assert (output / "manifest.json").is_file()
    assert not (output / ".incomplete").exists()
    assert len(list((output / "plots").glob("*.png"))) == 7
    html = (output / "report.html").read_text(encoding="utf-8")
    assert not (output / "report.md").exists()
    encoded_plots = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    assert len(encoded_plots) == 7
    for encoded, name in zip(encoded_plots, (
        "CPM", "GM", "HM", "SM", "DH", "DS", "Cp_export_error",
    )):
        assert base64.b64decode(encoded, validate=True) == (
            output / "plots" / f"{name}.png").read_bytes()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["files"]["report.html"]["sha256"] == hashlib.sha256(
        (output / "report.html").read_bytes()).hexdigest()
    assert "report.md" not in manifest["files"]
    assert (Path(config["candidate_directory"]) / "report.md").is_file()
    for stage in ("baseline", "corrected"):
        registry = json.loads((output / stage / "plugin/LCRefstates.json").read_text())
        assert registry["FE-BCC_A2"] == "GHSERFE"
        assert registry["FE-FCC_A1"] == {"offset": {"HM": [321.]}}
        dbf = Database(output / stage / "database.xml")
        assert float([p for p in dbf._parameters.all()
                      if p["phase_name"] == "FCC_A1"][0]["parameter"]) == 123
    assert all(p.read_bytes() == raw for p, raw in original.items())


def test_matching_target_declarations_can_coexist():
    declaration = {"phase": "BCC_A2", "constituent_array": [["FE"], ["VA"]]}
    _require_candidate_target({"provenance": {
        "caller": {"target": declaration},
        "selection_record": {"target": {**declaration, "site_ratios": [1., 3.]}},
    }}, {"phase": "BCC_A2", "configuration": ["FE", "VA"], "site_ratios": [1, 3]})


@pytest.mark.parametrize("override,match", [
    ({"phase": "FCC_A1"}, r"selection_record.target.*phase"),
    ({"constituent_array": [["VA"], ["FE"]]}, r"selection_record.target.*ordered constituents"),
    ({"site_ratios": [1, 1]}, r"selection_record.target.site_ratios"),
    ({"site_ratios": [True, 3]}, r"selection_record.target.site_ratios"),
    ({"site_ratios": ["1", 3]}, r"selection_record.target.site_ratios"),
])
def test_conflicting_selection_target_cannot_be_ignored(override, match):
    declaration = {"phase": "BCC_A2", "constituent_array": [["FE"], ["VA"]]}
    with pytest.raises(ValueError, match=match):
        _require_candidate_target({"provenance": {
            "caller": {"target": declaration},
            "selection_record": {"target": {**declaration, **override}},
        }}, {"phase": "BCC_A2", "configuration": ["FE", "VA"], "site_ratios": [1, 3]})


def test_candidate_target_is_not_inferred_from_input_rows():
    with pytest.raises(ValueError, match="explicitly declare a target"):
        _require_candidate_target({"provenance": {
            "caller": {"benchmark": {"scope": "BCC_A2 [[FE],[VA]]"}},
            "input_data": {"datasets": [{
                "phases": ["BCC_A2"],
                "solver": {"sublattice_configurations": [["FE", "VA"]],
                           "sublattice_site_ratios": [1, 3]},
            }]},
        }}, {"phase": "BCC_A2", "configuration": ["FE", "VA"], "site_ratios": [1, 3]})


@pytest.mark.parametrize("trial", ["selection_record"], indirect=True)
def test_selection_site_ratio_mismatch_creates_no_outputs(trial):
    config, output, _, _ = trial
    config["target"]["site_ratios"] = [1, 1]
    with pytest.raises(ValueError, match=r"selection_record.target.site_ratios"):
        run_unary_thermochemical_trial(config, output)
    assert not output.exists()


def load(config):
    return load_unary_thermochemical_data(
        config["datasets_directory"], phase="BCC_A2", components=["FE", "VA"],
        configuration=["FE", "VA"], site_ratios=[1, 3],
        increment_reference_temperature=298.15,
    )


def test_reader_distinguishes_increments_absolute_and_interphase_records(trial):
    config, _, _, _ = trial
    result = load(config)
    assert len(result["observations"]) == 9
    counts = {row["source"]: row["status"] for row in result["inventory"]}
    assert counts["disabled.json"] == "disabled"
    assert counts["interphase.json"] == "outside_target"
    for row in result["observations"]:
        assert row["reference_temperature"] == (
            298.15 if row["output"] in ("DH", "DS") else None)


@pytest.mark.parametrize("kind", [
    "basis", "shape", "nonfinite", "pressure", "reference",
])
def test_reader_rejects_malformed_selected_records(trial, kind):
    config, _, dataset, _ = trial
    record = dataset("HM", [300.], [0.])
    if kind == "basis":
        record["solver"]["sublattice_site_ratios"] = [1, 1]
    elif kind == "shape":
        record["values"] = [0.]
    elif kind == "nonfinite":
        record["values"][0][0][0] = float("nan")
    elif kind == "pressure":
        record["conditions"]["P"] = [1, 2]
    else:
        record.pop("reference")
    (Path(config["datasets_directory"]) / "invalid.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        load(config)


@pytest.mark.parametrize("field,value", [
    ("trusted_inputs", False), ("review_reason", ""), ("reference_convention", ""),
    ("normalization_basis", ""), ("scales", {}), ("grid", [0, 1]),
])
def test_invalid_trial_requests_create_no_outputs(trial, field, value):
    config, output, _, _ = trial
    config[field] = value
    with pytest.raises(ValueError):
        run_unary_thermochemical_trial(config, output)
    assert not output.exists()


def test_candidate_tampering_and_existing_destinations_are_refused(trial):
    config, output, _, _ = trial
    path = Path(config["candidate_directory"]) / "candidate.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="verification"):
        run_unary_thermochemical_trial(config, output)
    assert not output.exists()
    output.mkdir()
    with pytest.raises(ValueError, match="new"):
        run_unary_thermochemical_trial(config, output)


def test_changed_source_models_cannot_replace_candidate_definitions(trial):
    config, output, _, _ = trial
    path = Path(config["models_file"])
    data = json.loads(path.read_text())
    data["BCC_A2"]["einstein"]["theta"][0] = 400
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="match the candidate"):
        run_unary_thermochemical_trial(config, output)
    assert not output.exists()


def test_worker_failure_preserves_partial_evidence(trial):
    config, output, _, _ = trial
    Path(config["plugin_source"]).write_text('raise RuntimeError("fixture failure")')
    with pytest.raises(RuntimeError, match="partial evidence"):
        run_unary_thermochemical_trial(config, output)
    assert (output / ".incomplete").exists()
    assert (output / "baseline/generation.log").exists()
    assert not (output / "manifest.json").exists()


def test_html_report_failure_keeps_trial_incomplete_without_changing_inputs(
    trial, monkeypatch
):
    from libreCalphad.fitting import _thermochemical_report

    config, output, _, sources = trial
    original = {p: p.read_bytes() for p in sources.rglob("*") if p.is_file()}

    def fail(*args):
        raise OSError("Simulated HTML rendering failure")

    monkeypatch.setattr(_thermochemical_report, "render_trial_report", fail)
    with pytest.raises(OSError, match="HTML rendering failure"):
        run_unary_thermochemical_trial(config, output)
    assert (output / ".incomplete").is_file()
    assert len(list((output / "plots").glob("*.png"))) == 7
    assert not (output / "manifest.json").exists()
    assert all(p.read_bytes() == raw for p, raw in original.items())


def test_trial_cli_import_and_help_are_inert(tmp_path):
    script = (Path(__file__).parents[1] /
              "databases/LC-steels_validation/FE/FE-review-bcc.py")
    spec = importlib.util.spec_from_file_location("trial_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    process = subprocess.run([sys.executable, "-B", str(script), "--help"],
                             cwd=tmp_path, capture_output=True, text=True)
    assert process.returncode == 0
    assert "--trusted-inputs" in process.stdout
    assert not list(tmp_path.iterdir())


def _nonconverged(config):
    directory = Path(config["candidate_directory"])
    path = directory / "candidate.json"
    data = json.loads(path.read_text())
    data["outcome"] = "not_converged"
    data["optimizer"] = {
        "performed": True, "success": False, "status": 2, "message": "Limit.",
        "method": "Nelder-Mead", "iterations": 1, "evaluations": 3,
    }
    path.write_text(json.dumps(data))
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["candidate_outcome"] = "not_converged"
    manifest["files"]["candidate.json"]["sha256"] = hashlib.sha256(
        path.read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest))


def test_nonconverged_candidate_requires_acknowledgment(trial):
    config, output, _, _ = trial
    _nonconverged(config)
    with pytest.raises(ValueError, match="Non-converged"):
        run_unary_thermochemical_trial(config, output)
    assert not output.exists()


def test_nonconverged_trial_keeps_status_and_does_not_confer_approval(trial):
    config, output, _, _ = trial
    _nonconverged(config)
    config["acknowledge_nonconverged"] = True
    result = run_unary_thermochemical_trial(config, output)
    assert result["candidate_outcome"] == "not_converged"
    assert result["assessment_status"] == "unapproved"
    assert result["acknowledge_nonconverged"] is True


def test_only_increment_data_cannot_generate_corrected_database(trial):
    config, output, _, _ = trial
    for name in ("1.json", "2.json"):
        path = Path(config["datasets_directory"]) / name
        data = json.loads(path.read_text())
        data["disabled"] = True
        path.write_text(json.dumps(data))
    result = run_unary_thermochemical_trial(config, output)
    assert result["offset_status"] == "underdetermined"
    assert result["offsets"]["rank"] == 0
    assert not (output / "corrected").exists()
    assert (output / "manifest.json").exists()
    assert "underdetermined" in (output / "report.html").read_text()


def test_source_symbolic_caches_are_never_exported_as_coefficients():
    from libreCalphad.fitting.heat_capacity import _model_snapshot
    from libreCalphad.fitting.unary_trial import _export_models

    models = {"symbolic_LT": {"expression": "a*T+b*T**3",
                              "temp_bounds": [0, float("inf")],
                              "b": [2., "fit", 0], "a": [3., "fit", 1],
                              "variable_values": [999., 888.]}}
    snapshot = {"coefficients": {"symbolic_LT": {"a": 5., "b": 7.}},
                "provenance": {"model_configuration": _model_snapshot(models)}}
    result = _export_models(snapshot, models)
    assert result["symbolic_LT"]["a"] == [5., "fix"]
    assert result["symbolic_LT"]["b"] == [7., "fix"]
    assert "variable_values" not in result["symbolic_LT"]
    assert result["symbolic_LT"]["temp_bounds"][1] == float("inf")
    assert list(result["symbolic_LT"])[:2] == ["b", "a"]


def test_unexpected_native_contribution_is_not_silently_removed(trial):
    config, output, _, _ = trial
    path = Path(config["seed_database"])
    dbf = Database(path)
    dbf.add_parameter("GD", "BCC_A2", [["FE"], ["VA"]], 0, 1000)
    dbf.to_file(path, if_exists="overwrite")
    with pytest.raises(RuntimeError, match="generation failed"):
        run_unary_thermochemical_trial(config, output)
    assert "Undeclared native contribution GD" in (
        output / "baseline/generation.log").read_text()


@pytest.mark.parametrize("kind", ["incomplete", "symlink", "path_escape"])
def test_candidate_completion_and_paths_are_verified_before_output(trial, kind):
    config, output, _, _ = trial
    directory = Path(config["candidate_directory"])
    if kind == "incomplete":
        (directory / ".incomplete").write_text("partial")
    elif kind == "symlink":
        path = directory / "candidate.json"
        outside = directory.parent / "outside.json"
        outside.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(outside)
    else:
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["files"]["../escape.json"] = {"sha256": "not relevant"}
        (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        run_unary_thermochemical_trial(config, output)
    assert not output.exists()


def test_trial_modules_import_without_scientific_engines():
    code = '''import sys
class NoScience:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy', 'scipy', 'espei', 'refstate',
                                     'matplotlib', 'sympy', 'symengine', 'pycalphad'):
            raise AssertionError('Unexpected scientific import: ' + fullname)
sys.meta_path.insert(0, NoScience())
import libreCalphad.fitting.offsets
import libreCalphad.fitting.thermochemical
import libreCalphad.fitting.unary_trial
import libreCalphad.fitting._unary_trial_worker
import libreCalphad.fitting._thermochemical_report
'''
    process = subprocess.run([sys.executable, "-B", "-c", code],
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
