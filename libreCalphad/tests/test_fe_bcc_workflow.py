"""The BCC entry point fits isolated candidates, never a live assessment."""

from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from libreCalphad import fitting
from libreCalphad.fitting import plots
from libreCalphad.models import heat_capacity as hc
import numpy as np
import pytest
from scipy.optimize import OptimizeResult


ROOT = Path(__file__).resolve().parents[2]
FE_DIR = ROOT / "libreCalphad/databases/LC-steels_validation/FE"
SCRIPT = FE_DIR / "FE-fit-bcc.py"
LEGACY = FE_DIR / "FE-fit-bcc-legacy.py"


@pytest.fixture
def workflow(tmp_path):
    # Copy the script to a sandbox: even a regression to script-relative writes
    # cannot touch the live assessment or companion repository during a test.
    fe = tmp_path / "FE"
    fe.mkdir()
    script = fe / SCRIPT.name
    script.write_bytes(SCRIPT.read_bytes())
    models = {
        "BCC_A2": {
            "einstein": {"theta": [300., "fix"]},
            "xiong": {"beta": [2.2, "fix"], "p": [0.37, "fix"],
                      "Tc": [1043., "fix"]},
        },
        "FCC_A1": {"preserve": "unrelated configuration"},
    }
    model_file = fe / "FE-params.json"
    model_file.write_text(json.dumps(models))
    temperatures = np.array([0., 100., 300., 600., 1000.])
    capacities = hc._einstein_Cp(temperatures, theta=300)
    capacities += hc._xiong_Cp(temperatures, beta=2.2, p=0.37, Tc=1043)
    dataset = {
        "phases": ["BCC_A2"], "components": ["FE", "VA"], "output": "CPM",
        "conditions": {"P": 101325, "T": temperatures.tolist()},
        "solver": {"mode": "manual", "sublattice_site_ratios": [1, 3],
                   "sublattice_configurations": [["FE", "VA"]]},
        "values": [[[float(value)] for value in capacities]], "reference": "A",
    }
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    active = datasets / "active.json"
    active.write_text(json.dumps(dataset))
    for name, fields in {
        "disabled": {"disabled": True, "values": "ignored disabled payload"},
        "fcc": {"phases": ["FCC_A1"]},
        "hm": {"output": "HM"},
        "alloy": {"components": ["CR", "FE", "VA"]},
        "reversed": {"components": ["VA", "FE"]},
        "multiphase": {"phases": ["BCC_A2", "FCC_A1"]},
    }.items():
        (datasets / f"{name}.json").write_text(json.dumps({**dataset, **fields}))
    (datasets / "metadata.json").write_text('{"not": "a dataset"}')
    for name, content in {
        "_fitted_params.json": '{"FE": {"BCC_A2": {"preserve": true}}}',
        "_fit_diagnostics.json": '{"preserve": "diagnostics"}',
        "FE-BCC-CPM_fits.png": "preserve old plot",
        "LC-steels-input.xml": "preserve input database",
        "LC-steels-thermo.xml": "preserve generated database",
        "run_param_gen.yaml": "system:\n  datasets: nonexistent-legacy-input\n",
        "LCRefstates.json": '{"preserve": "registry"}',
        "LCSERparams.json": '{"preserve": "SER metadata"}',
    }.items():
        (fe / name).write_text(content)
    working = tmp_path / "unrelated-working-directory"
    working.mkdir()
    output = tmp_path / "candidate-001"
    spec = importlib.util.spec_from_file_location("isolated_fe_bcc_driver", script)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return SimpleNamespace(
        driver=driver, fe=fe, models=models, model_file=model_file,
        datasets=datasets, active=active, dataset=dataset, output=output,
        working=working, script=script,
    )


def arguments(workflow):
    return ["--datasets", str(workflow.datasets), "--models", str(workflow.model_file),
            "--output-dir", str(workflow.output)]


def input_hashes(workflow):
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in (workflow.fe, workflow.datasets)
        for path in directory.rglob("*") if path.is_file()
    }


def test_bcc_cli_saves_plots_and_diagnostics_without_changing_inputs(
    workflow, monkeypatch, capsys
):
    original = fitting.fit_heat_capacity_candidate
    calls = []

    def fit(data, models, **kwargs):
        assert [item["reference"] for item in data] == ["A"]
        assert models == workflow.models["BCC_A2"]
        assert models["xiong"]["p"] == [0.37, "fix"]
        calls.append(True)
        return original(data, models, **kwargs)

    monkeypatch.setattr(fitting, "fit_heat_capacity_candidate", fit)
    monkeypatch.chdir(workflow.working)
    before = input_hashes(workflow)
    assert workflow.driver.main(arguments(workflow)) == 0
    assert calls == [True]
    assert input_hashes(workflow) == before
    assert list(workflow.working.iterdir()) == []
    output = workflow.output
    candidate = json.loads((output / "candidate.json").read_text())
    assert candidate["outcome"] == "not_optimized"
    assert candidate["coefficients"]["xiong"]["p"] == 0.37
    assert candidate["optimizer"]["success"] is None
    assert len(list((output / "plots").glob("*.png"))) == 3
    assert (output / "report.md").is_file()
    assert (output / "diagnostics.json").is_file()
    assert (output / "manifest.json").is_file()
    assert not (output / ".incomplete").exists()
    caller = candidate["provenance"]["caller"]
    assert caller["target"] == {
        "phase": "BCC_A2", "constituent_array": [["FE"], ["VA"]],
    }
    assert caller["sources"] == [{
        "dataset": "active.json",
        "sha256": hashlib.sha256(workflow.active.read_bytes()).hexdigest(),
    }]
    assert caller["models_source"]["name"] == "FE-params.json"
    assert caller["models_source"]["sha256"] == hashlib.sha256(
        workflow.model_file.read_bytes()
    ).hexdigest()
    assert str(workflow.fe) not in json.dumps(caller)
    message = capsys.readouterr().out
    assert "not_optimized" in message and "report.md" in message
    assert "Unapproved candidate" in message


@pytest.mark.parametrize("success,outcome,exit_code", [
    (True, "converged", 0), (False, "not_converged", 1),
])
def test_optimizer_outcome_controls_exit_only_after_saving(
    workflow, monkeypatch, success, outcome, exit_code
):
    models = deepcopy(workflow.models)
    models["BCC_A2"]["einstein"]["theta"] = [250., "fit"]
    workflow.model_file.write_text(json.dumps(models))
    before = input_hashes(workflow)

    def minimize(fun, *, args, **kwargs):
        x = np.array([300.])
        return OptimizeResult(
            x=x, fun=fun(x, args), success=success, status=0 if success else 2,
            message="Converged." if success else "Iteration limit.", nit=200, nfev=500,
        )

    monkeypatch.setattr(hc, "minimize", minimize)
    assert workflow.driver.main(arguments(workflow)) == exit_code
    snapshot = json.loads((workflow.output / "candidate.json").read_text())
    assert snapshot["outcome"] == outcome
    assert snapshot["optimizer"]["success"] is success
    assert (workflow.output / "plots/cp_fit.png").is_file()
    assert (workflow.output / "manifest.json").is_file()
    assert input_hashes(workflow) == before


def test_invalid_candidate_is_saved_before_nonzero_exit(workflow):
    dataset = deepcopy(workflow.dataset)
    dataset["values"][0][1][0] = float("nan")
    workflow.active.write_text(json.dumps(dataset))
    before = input_hashes(workflow)
    assert workflow.driver.main(arguments(workflow)) == 1
    snapshot = json.loads((workflow.output / "candidate.json").read_text())
    assert snapshot["outcome"] == "invalid"
    assert snapshot["objective"]["value"] == {"kind": "nonfinite", "value": "Infinity"}
    assert len(list((workflow.output / "plots").glob("*.png"))) == 3
    assert (workflow.output / "manifest.json").is_file()
    assert input_hashes(workflow) == before


def test_selection_is_sorted_recursive_and_skips_disabled_payloads(workflow):
    folder = workflow.datasets / "nested"
    folder.mkdir()
    second = {**workflow.dataset, "reference": "B"}
    (folder / "second.json").write_text(json.dumps(second))
    selected, sources = workflow.driver._load_bcc_datasets(workflow.datasets)
    assert [item["reference"] for item in selected] == ["A", "B"]
    assert [source["dataset"] for source in sources] == [
        "active.json", "nested/second.json",
    ]


@pytest.mark.parametrize("p", [[0.37, "fit"], [0.25, "fix"], [], None])
def test_driver_rejects_conflicting_p_without_overwriting_it(workflow, monkeypatch, p):
    models = deepcopy(workflow.models)
    models["BCC_A2"]["xiong"]["p"] = p
    workflow.model_file.write_text(json.dumps(models))
    before = input_hashes(workflow)
    monkeypatch.setattr(fitting, "fit_heat_capacity_candidate",
                        lambda *a, **kw: pytest.fail("Fitter must not run"))
    with pytest.raises(SystemExit) as exc:
        workflow.driver.main(arguments(workflow))
    assert exc.value.code == 2
    assert input_hashes(workflow) == before
    assert not workflow.output.exists()


def test_driver_does_not_add_a_magnetic_or_melt_model(workflow):
    workflow.model_file.write_text(json.dumps({
        "BCC_A2": {"einstein": {"theta": [300., "fix"]}},
    }))
    assert workflow.driver.main(arguments(workflow)) == 0
    snapshot = json.loads((workflow.output / "candidate.json").read_text())
    assert list(snapshot["coefficients"]) == ["einstein"]


@pytest.mark.parametrize("kind", ["empty", "file", "symlink", "missing_parent"])
def test_output_preflight_prevents_fitting(workflow, monkeypatch, kind):
    if kind == "empty":
        workflow.output.mkdir()
    elif kind == "file":
        workflow.output.write_text("preserve")
    elif kind == "symlink":
        workflow.output.symlink_to(workflow.fe, target_is_directory=True)
    else:
        workflow.output = workflow.output / "new-child"
    before = input_hashes(workflow)
    monkeypatch.setattr(fitting, "fit_heat_capacity_candidate",
                        lambda *a, **kw: pytest.fail("Fitter must not run"))
    with pytest.raises(SystemExit) as exc:
        workflow.driver.main(arguments(workflow))
    assert exc.value.code == 2
    assert input_hashes(workflow) == before


@pytest.mark.parametrize("kind", ["datasets", "models", "no_data", "wrong_phase"])
def test_missing_inputs_or_selection_fail_without_an_output(workflow, kind):
    if kind == "datasets":
        workflow.datasets = workflow.datasets / "missing"
    elif kind == "models":
        workflow.model_file = workflow.fe / "missing.json"
    elif kind == "no_data":
        workflow.active.write_text(json.dumps({**workflow.dataset, "disabled": True}))
    else:
        workflow.model_file.write_text('{"FCC_A1": {}}')
    with pytest.raises(SystemExit) as exc:
        workflow.driver.main(arguments(workflow))
    assert exc.value.code == 2
    assert not workflow.output.exists()


@pytest.mark.parametrize("kind", [
    "shape", "multiple_pressure", "configuration", "site_ratios", "temperature",
    "negative_temperature", "reference", "disabled_flag", "invalid_json",
])
def test_malformed_selected_data_is_not_silently_dropped(workflow, kind):
    dataset = deepcopy(workflow.dataset)
    if kind == "shape":
        dataset["values"] = [20., 30.]
    elif kind == "multiple_pressure":
        dataset["conditions"]["P"] = [101325, 202650]
    elif kind == "configuration":
        dataset["solver"]["sublattice_configurations"] = [["FE", "FE"]]
    elif kind == "site_ratios":
        dataset["solver"]["sublattice_site_ratios"] = [1, -3]
    elif kind == "temperature":
        dataset["conditions"]["T"][0] = float("nan")
    elif kind == "negative_temperature":
        dataset["conditions"]["T"][0] = -1.
    elif kind == "reference":
        dataset.pop("reference")
    elif kind == "disabled_flag":
        dataset["disabled"] = "false"
    if kind == "invalid_json":
        workflow.active.write_text('{"malformed"')
    else:
        workflow.active.write_text(json.dumps(dataset))
    with pytest.raises(SystemExit) as exc:
        workflow.driver.main(arguments(workflow))
    assert exc.value.code == 2
    assert not workflow.output.exists()


def test_scalar_temperature_and_numeric_strings_are_cleaned_without_unit_conversion(
    workflow
):
    dataset = deepcopy(workflow.dataset)
    dataset["conditions"] = {"P": ["101325"], "T": "300"}
    dataset["values"] = [[["20.0"]]]
    cleaned = workflow.driver._prepare_dataset(dataset, "synthetic")
    assert cleaned["conditions"] == {"P": [101325.], "T": [300.]}
    assert cleaned["values"] == [[[20.]]]
    assert dataset["values"] == [[["20.0"]]]
    assert cleaned["solver"]["sublattice_site_ratios"] == [1., 3.]


def test_save_failure_returns_error_with_partial_evidence_and_unchanged_inputs(
    workflow, monkeypatch
):
    before = input_hashes(workflow)

    def fail(*args):
        raise OSError("Simulated plotting failure")

    monkeypatch.setattr(plots, "render_fit_plots", fail)
    with pytest.raises(SystemExit) as exc:
        workflow.driver.main(arguments(workflow))
    assert exc.value.code == 2
    assert (workflow.output / "candidate.json").is_file()
    assert (workflow.output / ".incomplete").is_file()
    assert not (workflow.output / "manifest.json").exists()
    assert input_hashes(workflow) == before


def test_programmatic_driver_errors_are_not_hidden_by_cli_handling(workflow):
    with pytest.raises(ValueError, match="declaration"):
        workflow.driver.run_bcc_candidate_fit(
            workflow.datasets, workflow.model_file, workflow.output,
            normalization_basis=" ",
        )


@pytest.mark.parametrize("argument", ["--datasets", "--models", "--output-dir"])
def test_all_source_and_destination_paths_are_required(workflow, argument):
    args = arguments(workflow)
    index = args.index(argument)
    del args[index:index + 2]
    with pytest.raises(SystemExit) as exc:
        workflow.driver.main(args)
    assert exc.value.code == 2
    assert not workflow.output.exists()


def test_export_cannot_be_enabled_as_a_fit_driver_switch(workflow):
    with pytest.raises(SystemExit) as exc:
        workflow.driver.main([*arguments(workflow), "--export"])
    assert exc.value.code == 2
    assert not workflow.output.exists()


@pytest.mark.parametrize("text", ['{"broken"', '[]', '{"BCC_A2": []}'])
def test_invalid_model_settings_fail_before_creating_output(workflow, text):
    workflow.model_file.write_text(text)
    before = input_hashes(workflow)
    with pytest.raises(SystemExit) as exc:
        workflow.driver.main(arguments(workflow))
    assert exc.value.code == 2
    assert not workflow.output.exists()
    assert input_hashes(workflow) == before


def test_normalization_declaration_can_be_overridden_without_converting_data(workflow):
    args = [*arguments(workflow), "--normalization-basis", "Explicit test basis"]
    assert workflow.driver.main(args) == 0
    snapshot = json.loads((workflow.output / "candidate.json").read_text())
    assert snapshot["provenance"]["normalization_basis"] == "Explicit test basis"
    assert snapshot["provenance"]["input_data"]["datasets"][0]["values"] == (
        workflow.dataset["values"]
    )


@pytest.mark.parametrize("fixed", [False, True])
def test_real_subprocess_cli_uses_explicit_paths_and_returns_an_exit_status(
    workflow, fixed
):
    if not fixed:
        models = deepcopy(workflow.models)
        models["BCC_A2"]["einstein"]["theta"] = [250., "fit"]
        workflow.model_file.write_text(json.dumps(models))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    before = input_hashes(workflow)
    args = ["--datasets", os.path.relpath(workflow.datasets, workflow.working),
            "--models", os.path.relpath(workflow.model_file, workflow.working),
            "--output-dir", os.path.relpath(workflow.output, workflow.working)]
    result = subprocess.run([sys.executable, "-B", str(workflow.script), *args],
                            cwd=workflow.working, env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert ("not_optimized" if fixed else "converged") in result.stdout
    assert "report.md" in result.stdout
    assert (workflow.output / "manifest.json").is_file()
    assert input_hashes(workflow) == before


@pytest.mark.parametrize("mode", ["import", "help", "fit"])
def test_driver_import_help_and_execution_do_not_discover_plugins(workflow, mode):
    # A fresh process guards the real entry point rather than relying on an ESPEI
    # installation, registry contents, prior imports, or the user's working tree.
    code = "\n".join([
        "import runpy, sys",
        "sys.path.insert(0, sys.argv[1])",
        "class NoPlugins:",
        "    def find_spec(self, fullname, *args):",
        "        if fullname.split('.')[0] in ('espei', 'refstate', 'skopt'):",
        "            raise AssertionError('Unexpected assessment dependency import')",
        "sys.meta_path.insert(0, NoPlugins())",
        "script, mode = sys.argv[2:4]",
        "if mode == 'import':",
        "    runpy.run_path(script, run_name='inert_driver_import')",
        "    assert not {'numpy', 'scipy', 'matplotlib'}.intersection(sys.modules)",
        "else:",
        "    sys.argv = [script, *(['--help'] if mode == 'help' else sys.argv[4:])]",
        "    runpy.run_path(script, run_name='__main__')",
    ])
    before = input_hashes(workflow)
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(ROOT), str(workflow.script), mode,
         *arguments(workflow)], cwd=workflow.working, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    if mode in ("import", "help"):
        assert not workflow.output.exists()
    assert input_hashes(workflow) == before


def test_legacy_help_and_missing_acknowledgment_do_not_start_the_assessment(tmp_path):
    for args, status in ((["--help"], 0), ([], 2)):
        result = subprocess.run([sys.executable, "-B", str(LEGACY), *args],
                                cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == status
        assert "run-legacy-assessment" in result.stdout + result.stderr
    assert list(tmp_path.iterdir()) == []


def test_driver_migration_and_shared_guide_are_documented():
    readme = (FE_DIR / "README.md").read_text()
    guide = (ROOT / "docs/candidate-fitting.md").read_text()
    assert "## BCC candidate-fit driver" in readme
    assert "FE-fit-bcc-legacy.py" in readme and "--run-legacy-assessment" in readme
    assert "docs/candidate-fitting.md" in readme
    assert "## BCC Fe driver" in guide
    assert "--datasets" in guide and "--models" in guide and "--output-dir" in guide
    assert "**1:** non-converged or invalid candidate" in guide
    assert "not an approved exporter" in readme
