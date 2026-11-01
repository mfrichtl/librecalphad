"""Staged FE:VA models implemented into an isolated multicomponent assessment."""

import base64
import hashlib
import json
from pathlib import Path
import shutil
import re

import pytest
from pycalphad import Database, variables as v
import symengine as se

from libreCalphad.fitting import fit_heat_capacity_candidate, save_candidate
from libreCalphad.fitting.unary_trial import run_unary_thermochemical_trial
from libreCalphad.fitting.unary_implementation import (
    plan_unary_trial_implementation, run_unary_trial_implementation,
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
        LCRefState[element, phase] = se.Piecewise(
            (se.Symbol(value), se.And(v.T > 0, v.T < 10000)), (0, True)
        ) if isinstance(value, str) else create_espei_custom_refstate_stable(value)
'''


@pytest.fixture(scope="module")
def saved_trial(tmp_path_factory):
    root = tmp_path_factory.mktemp("unary-implementation")
    models = {"BCC_A2": {"einstein": {"theta": [300., "fix"]},
                          "offset": {"HM": [10., "fix"], "SM": [2., "fix"]}}}
    paths = {}
    for name, value in (
        ("models_file", models),
        ("registry_file", {"FE": {"offset": {"HM": [999.]}},
                           "FE-BCC_A2": "GHSERFE"}),
        ("ser_file", {"FE": {"phase": "BCC_A2", "mass": 55.845,
                              "H298": 0., "S298": 27.28}}),
    ):
        paths[name] = str(root / f"{name}.json")
        Path(paths[name]).write_text(json.dumps(value))
    paths["plugin_source"] = str(root / "refstate.py")
    Path(paths["plugin_source"]).write_text(PLUGIN)
    dbf = Database()
    dbf.elements.update(["FE", "VA"])
    dbf.species.update([v.Species("FE"), v.Species("VA")])
    dbf.add_phase("BCC_A2", {}, [1, 3])
    dbf.add_phase_constituents("BCC_A2", [["FE"], ["VA"]])
    dbf.add_parameter("G", "BCC_A2", [["FE"], ["VA"]], 0, 777)
    dbf.symbols["GHSERFE"] = 999
    dbf.refstates.update(FE={"phase": "BCC_A2", "mass": 55.845, "H298": 7., "S298": 8.})
    paths["seed_database"] = str(root / "seed.xml")
    dbf.to_file(paths["seed_database"])
    datasets = root / "datasets"
    datasets.mkdir()
    records = []
    for output, values in (("CPM", [20., 23.]), ("GM", [-10000., -20000.]),
                           ("SM", [50., 60.])):
        record = {"phases": ["BCC_A2"], "components": ["FE", "VA"],
                  "output": output, "reference": "fixture",
                  "solver": {"mode": "manual", "sublattice_site_ratios": [1, 3],
                             "sublattice_configurations": [["FE", "VA"]]},
                  "conditions": {"T": [300., 600.], "P": 101325},
                  "values": [[[value] for value in values]]}
        (datasets / f"{output}.json").write_text(json.dumps(record))
        records.append(record)
    candidate = fit_heat_capacity_candidate(
        [records[0]], models["BCC_A2"], normalization_basis="fixture per mole atoms",
        provenance={"target": {"phase": "BCC_A2",
                               "constituent_array": [["FE"], ["VA"]]}},
    )
    save_candidate(candidate, root / "candidate")
    config = {**paths, "candidate_directory": str(root / "candidate"),
              "datasets_directory": str(datasets),
              "target": {"element": "FE", "phase": "BCC_A2", "components": ["FE", "VA"],
                         "configuration": ["FE", "VA"], "site_ratios": [1, 3],
                         "stable_symbol": "GHSERFE"},
              "scales": {"GM": 1000., "SM": 1.}, "trusted_inputs": True,
              "review_reason": "test", "reference_convention": "fixed fixture zero",
              "normalization_basis": "fixture per mole atoms",
              "increment_reference_temperature": 298.15,
              "grid": [100., 298.15, 300., 600.], "pressure": 101325.}
    run_unary_thermochemical_trial(config, root / "trial")
    return root


@pytest.fixture
def implementation(saved_trial, tmp_path):
    trial = tmp_path / "trial"
    shutil.copytree(saved_trial / "trial", trial)
    full = Database(saved_trial / "seed.xml")
    full.elements.add("NI")
    full.species.add(v.Species("NI"))
    full.refstates["NI"] = {"phase": "FCC_A1", "mass": 58.69, "H298": 10., "S298": 20.}
    full.phases["BCC_A2"].constituents = (
        frozenset([v.Species("FE"), v.Species("NI")]), frozenset([v.Species("VA")]),
    )
    full.add_parameter("G", "BCC_A2", [["NI"], ["VA"]], 0, 456)
    full.add_parameter("L", "BCC_A2", [["FE", "NI"], ["VA"]], 1, 123)
    full.add_phase("FCC_A1", {}, [1, 1])
    full.add_phase_constituents("FCC_A1", [["FE", "NI"], ["VA"]])
    full.symbols["SHARED"] = se.Symbol("GHSERFE") + 100
    full.add_parameter("G", "FCC_A1", [["FE"], ["VA"]], 0, se.Symbol("SHARED"))
    full.add_parameter("G", "FCC_A1", [["NI"], ["VA"]], 0, 789)
    full.symbols["GHSERNI"] = 12345
    seed = tmp_path / "full.xml"
    full.to_file(seed)
    registry = tmp_path / "registry.json"
    data = json.loads((saved_trial / "registry_file.json").read_text())
    data["NI"] = {"offset": {"HM": [456.]}}
    data["NI-FCC_A1"] = "GHSERNI"
    registry.write_text(json.dumps(data))
    return trial, {"stage": "corrected", "seed_database": seed,
                   "registry_file": registry, "output_directory": tmp_path / "result",
                   "review_reason": "<script>review</script>", "trusted_inputs": True,
                   "acknowledge_shared_symbols": True}


def test_regenerate_and_implement_into_full_multicomponent_database(implementation):
    trial, options = implementation
    protected = {p: p.read_bytes() for p in trial.rglob("*") if p.is_file()}
    protected.update({Path(options[k]): Path(options[k]).read_bytes()
                      for k in ("seed_database", "registry_file")})
    evidence = run_unary_trial_implementation(trial, **options)
    output = options["output_directory"]
    assert not (output / ".incomplete").exists()
    assert evidence["assessment_status"] == "unapproved"
    assert evidence["generation"]["fresh_process"] is True
    assert evidence["generation"]["reference_plugin_scope"] == (
        "selected_staged_plugin_only"
    )
    assert evidence["full_database_XML_preservation"]["status"] == "passed"
    for name, errors in evidence["max_absolute_difference_by_output"].items():
        if name == "seed_vs_implemented":
            continue
        assert max(errors.values()) < 1e-7
    impact = evidence["symbol_impact"]
    assert len(impact["parameter_consumers"]) == 1
    assert impact["parameter_consumers"][0]["phase"] == "FCC_A1"
    result = Database(output / "database.xml")
    original = Database(options["seed_database"])
    assert result.refstates == original.refstates
    assert result.phases["BCC_A2"].constituents == (
        original.phases["BCC_A2"].constituents
    )
    assert result.symbols["GHSERNI"] == original.symbols["GHSERNI"]
    assert len(result._parameters.all()) == len(original._parameters.all()) + 1  # THETA
    updated = json.loads((output / "LCRefstates.json").read_text())
    source = json.loads(Path(options["registry_file"]).read_text())
    assert updated["NI"] == source["NI"] and updated["NI-FCC_A1"] == "GHSERNI"
    manifest = json.loads((output / "manifest.json").read_text())
    for name, item in manifest["files"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == (
            item["sha256"]
        )
    html = (output / "report.html").read_text()
    assert html.count('src="data:image/png;base64,') == 4
    assert "&lt;script&gt;review&lt;/script&gt;" in html
    assert "<script>review</script>" not in html
    assert all(p.read_bytes() == data for p, data in protected.items())


def test_plan_has_no_fe_specific_contract_and_does_not_write(implementation):
    trial, options = implementation
    plan = plan_unary_trial_implementation(
        trial, stage="corrected", review_reason="inspect scope",
    )
    assert plan.target.constituent_array == (("FE",), ("VA",))
    assert plan.parameter_types == ("G", "THETA")
    assert plan.registry_keys == ("FE", "FE-BCC_A2")
    assert not options["output_directory"].exists()


@pytest.mark.parametrize("kind", ["hash", "incomplete", "escape", "symlink", "stage"])
def test_bad_source_evidence_is_refused_before_output(implementation, kind):
    trial, options = implementation
    if kind == "hash":
        path = trial / "corrected/models.json"
        path.write_text(path.read_text() + " ")
    elif kind == "incomplete":
        (trial / ".incomplete").write_text("partial")
    elif kind == "escape":
        path = trial / "manifest.json"
        data = json.loads(path.read_text())
        data["files"]["../escape"] = {"sha256": "invalid"}
        path.write_text(json.dumps(data))
    elif kind == "symlink":
        path = trial / "corrected/models.json"
        copy = trial.parent / "outside.json"
        copy.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(copy)
    else:
        options["stage"] = "unselected"
    with pytest.raises(ValueError):
        run_unary_trial_implementation(trial, **options)
    assert not options["output_directory"].exists()


def test_shared_symbol_acknowledgment_is_not_automatic(implementation):
    trial, options = implementation
    options["acknowledge_shared_symbols"] = False
    with pytest.raises(ValueError, match="Shared symbols"):
        run_unary_trial_implementation(trial, **options)
    assert (options["output_directory"] / ".incomplete").exists()
    impact = json.loads(
        (options["output_directory"] / "symbol-impact.json").read_text()
    )
    assert len(impact["parameter_consumers"]) == 1
    assert not (options["output_directory"] / "manifest.json").exists()


@pytest.mark.parametrize("kind", ["trust", "existing", "inside", "reason", "ratios",
                                  "tolerance"])
def test_invalid_requests_do_not_create_outputs(implementation, kind):
    trial, options = implementation
    if kind == "trust":
        options["trusted_inputs"] = False
    elif kind == "existing":
        options["output_directory"].mkdir()
    elif kind == "inside":
        options["output_directory"] = trial / "new-output"
    elif kind == "reason":
        options["review_reason"] = ""
    elif kind == "tolerance":
        options["xml_relative_tolerance"] = -1
    else:
        dbf = Database(options["seed_database"])
        dbf.phases["BCC_A2"].sublattices = (1, 9)
        dbf.to_file(options["seed_database"], if_exists="overwrite")
    with pytest.raises(ValueError):
        run_unary_trial_implementation(trial, **options)
    assert not (options["output_directory"] / "manifest.json").exists()


def test_rendering_failure_retains_partial_evidence_and_inputs(
    implementation, monkeypatch
):
    from libreCalphad.databases import _implementation_report

    trial, options = implementation
    source = Path(options["seed_database"]).read_bytes()

    def fail(*args):
        raise OSError("report failure")

    monkeypatch.setattr(_implementation_report, "save_implementation_report", fail)
    with pytest.raises(OSError, match="report failure"):
        run_unary_trial_implementation(trial, **options)
    assert (options["output_directory"] / ".incomplete").exists()
    assert (options["output_directory"] / "database.xml").exists()
    assert not (options["output_directory"] / "manifest.json").exists()
    assert Path(options["seed_database"]).read_bytes() == source


def _rewrite_trial_file(trial, name, data):
    path = trial / name
    path.write_text(json.dumps(data))
    manifest_path = trial / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


def test_nonconvergence_requires_a_new_implementation_acknowledgment(implementation):
    trial, options = implementation
    candidate = json.loads((trial / "candidate.json").read_text())
    candidate["optimizer"] = {
        "performed": True, "success": False, "status": 2, "message": "Limit.",
        "method": "Nelder-Mead", "iterations": 1, "evaluations": 3,
    }
    candidate["outcome"] = "not_converged"
    _rewrite_trial_file(trial, "candidate.json", candidate)
    report = json.loads((trial / "trial.json").read_text())
    report["candidate_outcome"] = "not_converged"
    _rewrite_trial_file(trial, "trial.json", report)
    with pytest.raises(ValueError, match="Non-converged"):
        run_unary_trial_implementation(trial, **options)
    assert not options["output_directory"].exists()
    evidence = run_unary_trial_implementation(
        trial, **options, acknowledge_nonconverged=True,
    )
    assert evidence["candidate_outcome"] == "not_converged"
    assert evidence["assessment_status"] == "unapproved"


@pytest.mark.parametrize("kind", ["models", "offsets", "registry", "target", "rank"])
def test_internal_stage_consistency_is_checked_even_with_valid_hashes(
    implementation, kind
):
    trial, options = implementation
    names = {"models": "corrected/models.json", "offsets": "offset-fit.json",
             "registry": "corrected/plugin/LCRefstates.json", "target": "trial.json",
             "rank": "offset-fit.json"}
    name = names[kind]
    data = json.loads((trial / name).read_text())
    if kind == "models":
        data["einstein"]["theta"][0] += 1
    elif kind == "offsets":
        data["delta_H"] += 1
    elif kind == "rank":
        data["rank"] = 1
    elif kind == "target":
        data["target"]["phase"] = "OTHER"
    else:
        data["FE-BCC_A2"] = "WRONG"
    _rewrite_trial_file(trial, name, data)
    with pytest.raises(ValueError):
        run_unary_trial_implementation(trial, **options)
    assert not options["output_directory"].exists()


def test_concurrent_source_edits_prevent_completion(implementation, monkeypatch):
    from libreCalphad.databases import _implementation_report

    trial, options = implementation
    render = _implementation_report.save_implementation_report

    def edit(*args):
        render(*args)
        path = Path(options["registry_file"])
        path.write_text(path.read_text() + " ")

    monkeypatch.setattr(_implementation_report, "save_implementation_report", edit)
    with pytest.raises(RuntimeError, match="input changed"):
        run_unary_trial_implementation(trial, **options)
    assert (options["output_directory"] / ".incomplete").exists()
    assert not (options["output_directory"] / "manifest.json").exists()


def test_shared_implementation_guidance_is_linked():
    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs/endmember-implementation.md").read_text()
    for name in ("EndmemberImplementationPlan", "apply_endmember_implementation",
                 "inspect_endmember_symbol_impact", "verify_implementation_roundtrip",
                 "run_unary_trial_implementation", "acknowledge_shared_symbols"):
        assert name in guide
    assert "no live promotion" in guide
    for relative in ("docs/thermochemical-trials.md",
                     "docs/unary-reference-state-export.md",
                     "libreCalphad/databases/LC-steels_validation/FE/README.md"):
        assert "endmember-implementation.md" in (root / relative).read_text()


def test_baseline_stage_does_not_apply_corrected_offsets(implementation):
    trial, options = implementation
    options["stage"] = "baseline"
    evidence = run_unary_trial_implementation(trial, **options)
    assert evidence["stage"] == "baseline"
    actual = json.loads((options["output_directory"] / "LCRefstates.json").read_text())
    expected = json.loads((trial / "baseline/models.json").read_text())
    assert actual["FE"] == expected
    corrected = json.loads((trial / "corrected/models.json").read_text())
    assert actual["FE"]["offset"] != corrected["offset"]


@pytest.mark.parametrize("kind,exception,match", [
    ("ordering", NotImplementedError, "Ordering coupling"),
    ("undeclared_native", RuntimeError, "generation failed"),
])
def test_unsupported_full_seed_requires_review(implementation, kind, exception, match):
    trial, options = implementation
    dbf = Database(options["seed_database"])
    if kind == "ordering":
        dbf.phases["BCC_A2"].model_hints.update(
            ordered_phase="BCC_A2", disordered_phase="FCC_A1",
        )
    else:
        dbf.add_parameter("GD", "BCC_A2", [["FE"], ["VA"]], 0, 1000)
    dbf.to_file(options["seed_database"], if_exists="overwrite")
    with pytest.raises(exception, match=match):
        run_unary_trial_implementation(trial, **options)
    assert not (options["output_directory"] / "manifest.json").exists()


def test_isolated_seed_refuses_missing_element_SER(implementation):
    from libreCalphad.fitting.unary_implementation import _isolated_seed

    trial, options = implementation
    plan = plan_unary_trial_implementation(
        trial, stage="corrected", review_reason="test",
    )
    spec = json.loads((trial / "corrected/specification.json").read_text())
    dbf = Database(options["seed_database"])
    del dbf.refstates["FE"]
    with pytest.raises(ValueError, match="SER metadata for FE"):
        _isolated_seed(dbf, plan, spec)


@pytest.mark.parametrize("edit_source", [False, True])
def test_context_preview_does_not_acknowledge_shared_effects_or_refit(
    implementation, monkeypatch, edit_source
):
    trial, options = implementation
    options["acknowledge_shared_symbols"] = False
    options["preview_only"] = True
    datasets = trial.parent / "context-data"
    datasets.mkdir()
    record = {"components": ["FE", "VA"], "phases": ["BCC_A2", "FCC_A1"],
              "solver": {"mode": "manual", "sublattice_site_ratios": [1, 3],
                         "sublattice_configurations": [["FE", "VA"]]},
              "conditions": {"T": [300., 600.], "P": 101325},
              "output": "DH-BCC_A2-FCC_A1", "values": [[[10.], [20.]]],
              "reference": "pair <script>context</script>"}
    (datasets / "pair.json").write_text(json.dumps(record))
    config = {"normalization_basis": "declared per mole atoms, no conversion",
              "endmembers": {}, "comparisons": [
                  {"id": "pair", "dataset_output": record["output"],
                   "dataset_phases": record["phases"],
                   "dataset_components": ["FE", "VA"], "solver_endmember": "bcc",
                   "property": "HM", "terms": [
                       {"endmember": "fcc", "coefficient": 1},
                       {"endmember": "bcc", "coefficient": -1},
                   ],
                   "reference_convention": "declared H_FCC - H_BCC at common T/P"},
              ]}
    for name, phase, ratios in (("bcc", "BCC_A2", [1, 3]), ("fcc", "FCC_A1", [1, 1])):
        config["endmembers"][name] = {
            "target": {"phase": phase, "constituent_array": [["FE"], ["VA"]]},
            "site_ratios": ratios, "components": ["FE", "NI", "VA"],
        }
    options.update(context_datasets_directory=datasets, context_configuration=config)
    original = (trial / "offset-fit.json").read_bytes()

    def no_fit(*args, **kwargs):
        raise AssertionError("Context review must not refit offsets")

    monkeypatch.setattr("libreCalphad.fitting.offsets.fit_thermochemical_offsets",
                        no_fit)
    if edit_source:
        from libreCalphad.databases import _implementation_report
        render = _implementation_report.save_implementation_report

        def edit(*args):
            render(*args)
            path = datasets / "pair.json"
            path.write_text(path.read_text() + " ")

        monkeypatch.setattr(_implementation_report, "save_implementation_report", edit)
        with pytest.raises(RuntimeError, match="Context datasets changed"):
            run_unary_trial_implementation(trial, **options)
        output = options["output_directory"]
        assert (output / ".incomplete").exists()
        assert not (output / "manifest.json").exists()
        assert (trial / "offset-fit.json").read_bytes() == original
        return
    evidence = run_unary_trial_implementation(trial, **options)
    output = options["output_directory"]
    assert evidence["mode"] == "hypothetical_preview"
    assert evidence["acknowledge_shared_symbols"] is False
    assert evidence["shared_symbol_acknowledgment_required"] is True
    assert not (output / "database.xml").exists()
    assert not (output / "LCRefstates.json").exists()
    assert (output / "preview.xml").exists()
    assert (output / "registry-preview.json").exists()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["mode"] == "hypothetical_preview"
    for name, item in manifest["files"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == (
            item["sha256"]
        )
    assert (output / "inputs/context-datasets/pair.json").read_bytes() == (
        datasets / "pair.json").read_bytes()
    context = json.loads((output / "context-review.json").read_text())
    assert len(context["observations"]) == 2
    assert context["consumer_coverage"][0]["mapped_endmembers"] == ["fcc"]
    html = (output / "report.html").read_text()
    assert "&lt;script&gt;context&lt;/script&gt;" in html
    assert html.count('src="data:image/png;base64,') == 7
    encoded = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    for value, path in zip(encoded, sorted((output / "plots").glob("*.png"))):
        assert base64.b64decode(value, validate=True) == path.read_bytes()
    assert (trial / "offset-fit.json").read_bytes() == original


@pytest.mark.parametrize("options_update", [
    {"context_configuration": {}}, {"context_datasets_directory": "unused"},
    {"preview_only": True, "acknowledge_shared_symbols": True}, {"preview_only": "yes"},
])
def test_invalid_context_preview_requests_fail_before_output(
    implementation, options_update
):
    trial, options = implementation
    options.update(options_update)
    with pytest.raises(ValueError):
        run_unary_trial_implementation(trial, **options)
    assert not options["output_directory"].exists()
