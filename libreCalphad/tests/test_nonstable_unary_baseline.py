"""Disposable nonstable generation, never a live assessment or offset fit."""

import base64
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from pycalphad import Database, Model, variables as v
import pytest
import symengine as se

from libreCalphad.fitting import fit_heat_capacity_candidate, save_candidate
from libreCalphad.fitting.unary_baseline import run_nonstable_unary_baseline
from libreCalphad.fitting.unary_trial import run_unary_thermochemical_trial
from libreCalphad.tests.test_unary_thermochemical_trial import PLUGIN, _nonconverged


def save_models(config, models, name="candidate"):
    root = Path(config["models_file"]).parent.parent
    target = config["target"]
    phase = target["phase"]
    Path(config["models_file"]).write_text(json.dumps({phase: models}))
    selected = fit_heat_capacity_candidate(
        [{"output": "CPM", "reference": "synthetic fixture",
          "conditions": {"T": [300., 600., 1000.]}, "values": [20., 21., 22.]}],
        models, normalization_basis=config["normalization_basis"],
        provenance={"target": {"phase": phase,
                               "constituent_array": [[s] for s in target["configuration"]],
                               "site_ratios": target["site_ratios"]}},
    )
    path = root / name
    save_candidate(selected, path)
    config["candidate_directory"] = str(path)
    return selected


@pytest.fixture
def baseline(tmp_path):
    inputs = tmp_path / "sources"
    inputs.mkdir()
    paths = {name: inputs / filename for name, filename in (
        ("models_file", "models.json"), ("registry_file", "LCRefstates.json"),
        ("ser_file", "LCSERparams.json"), ("seed_database", "seed.xml"),
        ("plugin_source", "refstate.py"),
    )}
    paths["registry_file"].write_text(json.dumps({
        "FE": {"offset": {"HM": [999.], "SM": [4.]}}, "FE-BCC_A2": "GHSERFE",
        "FE-FCC_A1": {"offset": {"HM": [-777.]}}, "FE-GAS": "GHSERFE",
    }))
    paths["ser_file"].write_text(json.dumps({"FE": {
        "phase": "BCC_A2", "mass": 55.845, "H298": 0., "S298": 27.28,
    }}))
    paths["plugin_source"].write_text(PLUGIN)
    db = Database()
    db.elements.update(["FE", "VA"])
    db.species.update([v.Species("FE"), v.Species("VA")])
    for phase, ratios, expr in (
        ("BCC_A2", [1, 3], se.Symbol("GHSERFE")),
        ("FCC_A1", [1, 1], se.Symbol("GFCCFE")),
        ("GAS", [1, 1], se.Symbol("SHAREDFCC") + se.Symbol("GHSERFE")),
    ):
        db.add_phase(phase, {}, ratios)
        db.add_phase_constituents(phase, [["FE"], ["VA"]])
        db.add_parameter("G", phase, [["FE"], ["VA"]], 0, expr)
    db.add_parameter("GD", "FCC_A1", [["FE"], ["VA"]], 0, 111.)
    db.add_parameter("GD", "BCC_A2", [["FE"], ["VA"]], 0, 222.)
    db.symbols.update({"GHSERFE": 17.-3.*v.T, "GFCCFE": -777., "GHSERVA": 0,
                       "SHAREDFCC": se.Symbol("GFCCFE")})
    db.refstates["FE"] = {"phase": "BCC_A2", "mass": 55.845, "H298": 7., "S298": 8.}
    db.refstates["VA"] = {"phase": "BLANK", "mass": 0., "H298": 0., "S298": 0.}
    db.to_file(paths["seed_database"])
    models = {
        "symbolic": {"expression": "k*T", "k": [0.002, "fix"], "temp_bounds": [0., 10000.]},
        "two-state": {"expression": "a+b*T+c*T*log(T)", "a": [15000., "fix"],
                      "b": [-5., "fix"], "c": [-1., "fix"],
                      "symbols": ["WRONG"], "variable_values": [-999.]},
        "offset": {"HM": [10., "fix"], "SM": [2., "fix"],
                   "HM_increment": 9., "SM_increment": 0.1},
    }
    config = {
        **{name: str(path) for name, path in paths.items()},
        "target": {"element": "FE", "phase": "FCC_A1", "reference_role": "nonstable",
                   "stable_phase": "BCC_A2", "stable_symbol": "GHSERFE",
                   "phase_symbol": "GFCCFE", "registry_key": "FE-FCC_A1",
                   "components": ["FE", "VA"], "configuration": ["FE", "VA"],
                   "site_ratios": [1., 1.]},
        "review_reason": "isolated baseline <review>", "reference_convention": "fixture only",
        "normalization_basis": "fixture molar basis", "trusted_inputs": True,
        "reset_offsets": True, "grid": [100., 300., 600., 1000., 2000.], "pressure": 101325.,
    }
    save_models(config, models)
    return config, tmp_path / "baseline-review", models, inputs


def independent(t, r):
    t = np.asarray(t, dtype=float)
    gap = 15000.-5.*t-t*np.log(t)
    fraction = np.exp(-np.logaddexp(0., gap/(r*t)))
    g = -r*t*np.logaddexp(0., -gap/(r*t))
    h = fraction*(15000.+t)
    return {"GM": g, "HM": h, "SM": (h-g)/t,
            "CPM": fraction+fraction*(1.-fraction)*(15000.+t)**2/(r*t*t)}


def test_real_nonstable_generation_is_scoped_native_only_and_never_fits(baseline, monkeypatch):
    from libreCalphad.fitting import offsets

    config, output, _, inputs = baseline
    original_config = deepcopy(config)
    original = {p: p.read_bytes() for p in inputs.rglob("*") if p.is_file()}
    def forbidden(*args, **kwargs):
        raise AssertionError("Baseline must not fit offsets")
    monkeypatch.setattr(offsets, "fit_thermochemical_offsets", forbidden)
    monkeypatch.setenv("PYTHONWARNINGS", "error")
    report = run_nonstable_unary_baseline(config, output)
    assert report["offset_status"] == "not_fitted"
    assert report["candidate_outcome"] == "not_optimized"
    assert report["ready_for_calibration"] is False
    assert report["saved_Cp_consistency"]["max_absolute_difference"] == 0.
    assert report["native_two_state_policy"] == "GD_only_not_also_registry_Gibbs"
    assert len(report["offset_resets"]) == 4
    assert not (output / "corrected").exists()
    assert not (output / "offset-fit.json").exists()
    assert not (output / "trial.json").exists()
    stage = output / "baseline"
    registry = json.loads((stage / "plugin/LCRefstates.json").read_text())
    old_registry = json.loads(Path(config["registry_file"]).read_text())
    assert {k: v for k, v in registry.items() if k != "FE-FCC_A1"} == {
        k: v for k, v in old_registry.items() if k != "FE-FCC_A1"
    }
    assert "two-state" not in registry["FE-FCC_A1"]
    assert "HM_increment" not in registry["FE-FCC_A1"]["offset"]
    assert (stage / "plugin/LCSERparams.json").read_bytes() == Path(config["ser_file"]).read_bytes()
    full_models = json.loads((stage / "models.json").read_text())
    assert full_models["two-state"]["a"] == [15000., "fix"]
    generation = report["baseline_generation"]
    assert generation["replaced_stable_symbol"] is False
    assert generation["fresh_process"] and generation["staged_plugin_bindings"]
    assert generation["process_id"] != os.getpid()
    assert generation["native_parameter_types"] == ["GD"]
    preservation = generation["preservation"]
    assert preservation["stable_symbol_preserved"]
    assert preservation["metadata_preserved"]
    assert preservation["unselected_records_preserved"]
    assert preservation["symbol_impact"]["parameter_consumers"][0]["phase"] == "GAS"
    assert generation["stored_XML_preservation"]["status"] == "passed"
    seed = Database(config["seed_database"])
    generated = Database(stage / "database.xml")
    for symbol in ("GHSERFE", "GHSERVA", "SHAREDFCC"):
        assert generated.symbols[symbol] == seed.symbols[symbol]
    assert generated.refstates == seed.refstates
    for phase in ("BCC_A2", "GAS"):
        assert [dict(r) for r in generated._parameters.all() if r["phase_name"] == phase] == [
            dict(r) for r in seed._parameters.all() if r["phase_name"] == phase
        ]
    gd = [r for r in generated._parameters.all()
          if r["phase_name"] == "FCC_A1" and r["parameter_type"] == "GD"]
    assert len(gd) == 1
    assert float(gd[0]["parameter"].subs({v.T: 300.})) == pytest.approx(15000.-1500.-300.*np.log(300.))
    assert float(gd[0]["parameter"].subs({v.T: 10000.})) == 0.
    # Independent total phase formulas: symbolic Cp plus exactly one native
    # two-state term. Use the installed native R, not the fitter's R.
    t = np.asarray(config["grid"])
    expected = independent(t, float(v.R))
    expected["GM"] -= 0.001*t*t
    expected["HM"] += 0.001*t*t
    expected["SM"] += 0.002*t
    expected["CPM"] += 0.002*t
    evaluation = json.loads((stage / "evaluation.json").read_text())
    for output_name, values in expected.items():
        actual = [r["predicted"] for r in evaluation["grid"] if r["output"] == output_name]
        np.testing.assert_allclose(actual, values, rtol=1e-8, atol=1e-8)
        indices = [i for i, row in enumerate(evaluation["grid"]) if row["output"] == output_name]
        before = [evaluation["roundtrip"]["before"][i] for i in indices]
        np.testing.assert_allclose(before, values, rtol=1e-8, atol=1e-8)
    model = Model(generated, ["FE", "VA"], "FCC_A1")
    assert "2st" in model.models
    html = (output / "report.html").read_text()
    assert "not fitted" in html and "No observations selected" in html
    assert "isolated baseline &lt;review&gt;" in html
    for name, encoded in zip(("CPM", "GM", "HM", "SM", "DH", "DS", "Cp_export_error"),
                             re.findall(r'src="data:image/png;base64,([^"]+)"', html)):
        assert base64.b64decode(encoded) == (output / "plots" / f"{name}.png").read_bytes()
    assert len(re.findall('src="data:image/png;base64,', html)) == 7
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["completion_status"] == "complete"
    assert not (output / ".incomplete").exists()
    for name, evidence in manifest["files"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == evidence["sha256"]
    assert all(p.read_bytes() == raw for p, raw in original.items())
    assert config == original_config


@pytest.mark.parametrize("field,value", [
    ("trusted_inputs", False), ("review_reason", ""), ("reference_convention", ""),
    ("normalization_basis", "different"), ("reset_offsets", None),
    ("grid", [0., 300.]), ("pressure", -1.), ("xml_relative_tolerance", -1.),
])
def test_invalid_baseline_requests_create_no_outputs(baseline, field, value):
    config, output, _, _ = baseline
    config[field] = value
    with pytest.raises(ValueError):
        run_nonstable_unary_baseline(config, output)
    assert not output.exists()


@pytest.mark.parametrize("field,value", [
    ("reference_role", "stable"), ("registry_key", "FE"), ("phase_symbol", "GHSERFE"),
    ("stable_phase", "FCC_A1"), ("stable_symbol", "WRONG"), ("site_ratios", [2, 1]),
])
def test_explicit_target_mappings_are_required(baseline, field, value):
    config, output, _, _ = baseline
    config["target"][field] = value
    with pytest.raises(ValueError):
        run_nonstable_unary_baseline(config, output)
    assert not output.exists()


def test_nonstable_target_cannot_reach_old_offset_runner(baseline):
    config, output, _, _ = baseline
    with pytest.raises(ValueError, match="stable unary targets only"):
        run_unary_thermochemical_trial(config, output)
    assert not output.exists()


def test_nonconverged_status_requires_fresh_baseline_acknowledgment(baseline):
    config, output, _, _ = baseline
    _nonconverged(config)
    with pytest.raises(ValueError, match="Non-converged"):
        run_nonstable_unary_baseline(config, output)
    assert not output.exists()
    config["acknowledge_nonconverged"] = True
    report = run_nonstable_unary_baseline(config, output)
    assert report["candidate_outcome"] == "not_converged"
    assert report["assessment_status"] == "unapproved"


def test_explicit_no_reset_keeps_saved_offsets_without_fitting(baseline):
    config, output, _, _ = baseline
    config["reset_offsets"] = False
    report = run_nonstable_unary_baseline(config, output)
    assert report["offset_resets"] == []
    models = json.loads((output / "baseline/models.json").read_text())
    assert models["offset"]["HM"] == [10., "fix"]
    assert models["offset"]["SM"] == [2., "fix"]
    evaluation = json.loads((output / "baseline/evaluation.json").read_text())
    t = np.asarray(config["grid"])
    expected = independent(t, float(v.R))["GM"] - 0.001*t*t + 10.-2.*t
    np.testing.assert_allclose([r["predicted"] for r in evaluation["grid"] if r["output"] == "GM"],
                               expected, rtol=1e-8, atol=1e-8)


def test_liquid_export_window_does_not_rewrite_implicit_cp_bounds(baseline):
    config, output, models, _ = baseline
    path = Path(config["seed_database"])
    db = Database(path)
    db.add_phase("LIQUID", {}, [1])
    db.add_phase_constituents("LIQUID", [["FE"]])
    db.to_file(path, if_exists="overwrite")
    config["target"].update(phase="LIQUID", phase_symbol="GLIQFE", registry_key="FE-LIQUID",
                            configuration=["FE"], site_ratios=[1])
    models["symbolic"].pop("temp_bounds")
    save_models(config, models, "liquid-cp")
    config["grid"] = [1000., 9999., 10000., 10001.]
    with pytest.raises(ValueError, match="Symbolic bounds"):
        run_nonstable_unary_baseline(config, output)
    config["default_symbolic_export_window"] = [0, 5000]
    with pytest.raises(ValueError, match="only for omitted symbolic bounds"):
        run_nonstable_unary_baseline(config, output)
    assert not output.exists()
    config["default_symbolic_export_window"] = [0, 10000]
    report = run_nonstable_unary_baseline(config, output)
    assert report["default_symbolic_export_windows"] == {"symbolic": [0, 10000]}
    original = json.loads((output / "inputs/source-models.json").read_text())
    assert "temp_bounds" not in original["LIQUID"]["symbolic"]
    staged = json.loads((output / "baseline/models.json").read_text())
    assert staged["symbolic"]["temp_bounds"] == [0, 10000]
    cp = json.loads((output / "Cp-comparison.json").read_text())
    assert cp[0]["difference"] == pytest.approx(0., abs=1e-3)
    db = Database(output / "baseline/database.xml")
    assert float(db.symbols["GLIQFE"].subs({v.T: 10000.})) == 0.


def test_inconsistent_named_predictions_are_refused_before_output(baseline):
    config, output, _, _ = baseline
    directory = Path(config["candidate_directory"])
    path = directory / "candidate.json"
    snapshot = json.loads(path.read_text())
    snapshot["predictions"][0] += 1.
    path.write_text(json.dumps(snapshot))
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["candidate.json"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Cp predictions differ"):
        run_nonstable_unary_baseline(config, output)
    assert not output.exists()


@pytest.mark.parametrize("resource", ["registry", "seed_copy"])
def test_staged_input_mutations_cannot_complete_a_bundle(baseline, resource):
    config, output, _, _ = baseline
    path = Path(config["plugin_source"])
    if resource == "registry":
        statement = 'path = Path(__file__).with_name("LCRefstates.json")'
    else:
        statement = 'path = Path(__file__).parents[2] / "inputs/seed.xml"'
    path.write_text(PLUGIN + f'\n{statement}\npath.write_text(path.read_text() + " ")\n')
    with pytest.raises(RuntimeError, match="changed"):
        run_nonstable_unary_baseline(config, output)
    assert (output / ".incomplete").exists()
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize("defect", ["stable_alias", "models", "candidate_hash", "existing"])
def test_source_and_destination_guards(baseline, defect):
    config, output, _, _ = baseline
    if defect == "stable_alias":
        path = Path(config["registry_file"])
        registry = json.loads(path.read_text())
        registry["FE-BCC_A2"] = "WRONG"
        path.write_text(json.dumps(registry))
    elif defect == "models":
        path = Path(config["models_file"])
        models = json.loads(path.read_text())
        models["FCC_A1"]["two-state"]["a"][0] += 1.
        path.write_text(json.dumps(models))
    elif defect == "candidate_hash":
        path = Path(config["candidate_directory"]) / "candidate.json"
        path.write_text(path.read_text() + " ")
    else:
        output.mkdir()
    with pytest.raises(ValueError):
        run_nonstable_unary_baseline(config, output)
    if defect != "existing":
        assert not output.exists()


@pytest.mark.parametrize("defect", ["undeclared_native", "duplicate_GD", "duplicate_G",
                                   "missing_stable", "missing_vacancy_symbol", "outside_element"])
def test_worker_scope_failures_preserve_incomplete_evidence(baseline, defect):
    config, output, _, _ = baseline
    path = Path(config["seed_database"])
    db = Database(path)
    if defect == "undeclared_native":
        db.add_parameter("THETA", "FCC_A1", [["FE"], ["VA"]], 0, np.log(300.))
    elif defect == "duplicate_GD":
        db.add_parameter("GD", "FCC_A1", [["FE"], ["VA"]], 1, 123.)
    elif defect == "duplicate_G":
        db.add_parameter("G", "FCC_A1", [["FE"], ["VA"]], 1, 123.)
    elif defect == "missing_stable":
        del db.symbols["GHSERFE"]
    elif defect == "missing_vacancy_symbol":
        del db.symbols["GHSERVA"]
    else:
        db.elements.add("NI")
        db.species.add(v.Species("NI"))
    db.to_file(path, if_exists="overwrite")
    with pytest.raises(RuntimeError, match="partial evidence"):
        run_nonstable_unary_baseline(config, output)
    assert (output / ".incomplete").exists()
    assert (output / "baseline/generation.log").exists()
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize("resource", ["SER", "hints", "symbol", "record"])
def test_unselected_preservation_checks_reject_actual_changes(baseline, resource):
    from libreCalphad.databases.endmember_implementation import _copy_database
    from libreCalphad.fitting._unary_trial_worker import _nonstable_preservation

    config, _, _, _ = baseline
    seed = Database(config["seed_database"])
    generated = _copy_database(seed)
    if resource == "SER":
        generated.refstates["FE"]["H298"] += 1.
    elif resource == "hints":
        generated.phases["BCC_A2"].model_hints["ihj_magnetic_structure_factor"] = 0.25
    elif resource == "symbol":
        generated.symbols["GHSERFE"] += 1.
    else:
        generated.add_parameter("THETA", "BCC_A2", [["FE"], ["VA"]], 0, 5.)
    spec = {**config["target"], **{name: config[name] for name in (
        "normalization_basis", "reference_convention", "review_reason",
    )}}
    with pytest.raises(RuntimeError, match="outside the selected scope"):
        _nonstable_preservation(seed, generated, spec, {"G", "GD"})


def test_full_native_models_and_melt_are_retained_without_parity_claim(baseline):
    config, output, models, _ = baseline
    models["einstein"] = {"theta": [300., "fix"]}
    models["xiong"] = {"beta": [0.7, "fix"], "p": [0.25, "fix"], "Tn": [67., "fix"]}
    models["melt"] = {"T_melt": [1811., "fix"], "liquid_Cp": [46., "fix"],
                      "a": [21., "fix"], "b": [3e20, "fix"], "c": [-2e40, "fix"],
                      "solid_enthalpy": [-16500.], "solid_entropy": [-113.]}
    save_models(config, models, "candidate-full")
    path = Path(config["seed_database"])
    db = Database(path)
    db.phases["FCC_A1"].model_hints.update({"ihj_magnetic_structure_factor": 0.25,
                                          "ihj_magnetic_afm_factor": 0})
    db.to_file(path, if_exists="overwrite")
    config["grid"] = [66.999, 67., 67.001, 1000., 1810.999, 1811., 1811.001, 2000.]
    report = run_nonstable_unary_baseline(config, output)
    assert report["baseline_generation"]["native_parameter_types"] == ["BMAGN", "GD", "NT", "THETA"]
    assert len(report["offset_resets"]) == 6
    assert report["ready_for_calibration"] is False
    assert "melting continuity" in report["not_checked"]
    assert report["max_absolute_Cp_export_difference"] > 0
    staged = json.loads((output / "baseline/models.json").read_text())
    assert staged["melt"]["solid_enthalpy"] == [0., "fix"]
    assert staged["melt"]["solid_entropy"] == [0., "fix"]


def test_baseline_module_import_is_lightweight():
    code = '''import sys
class NoScience:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy', 'scipy', 'espei', 'refstate',
                                     'matplotlib', 'sympy', 'symengine', 'pycalphad'):
            raise AssertionError('Unexpected scientific import: ' + fullname)
sys.meta_path.insert(0, NoScience())
import libreCalphad.fitting.unary_baseline
'''
    subprocess.run([sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True)
