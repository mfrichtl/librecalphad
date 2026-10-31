"""File/CLI integration uses synthetic FE inputs, never live assessment files."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys

from pycalphad import Database, variables as v
import pytest
import symengine as se

from libreCalphad.databases.endmember_audit_runner import (
    _ADAPTERS, run_endmember_audit, run_endmember_audit_files,
)


SCRIPT = (Path(__file__).resolve().parents[1]
          / "databases/LC-steels_validation/FE/audit_export.py")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples/endmember_export_audit"
DRAFT = SCRIPT.with_name("FE-BCC_A2-audit.draft.json")


@pytest.fixture
def driver():
    return runpy.run_path(str(SCRIPT))


def check(name, kind, **options):
    return {"check_id": name, "target": "bcc", "kind": kind, "options": options}


@pytest.fixture
def bundle(tmp_path, driver):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    models = {
        # ln(e)=1 is exactly representable across the synthetic XML round-trip.
        "einstein": {"theta": [math.e, "fit", 7]},
        "offset": {"HM": [100, "fix"], "SM": [2, "fix"]},
        "xiong": {"beta": [2.0], "Tc": [1000.0], "p": [0.25]},
        "two-state": {"expression": "a + b*T", "a": [10000.0], "b": [5.0],
                      "symbols": ["WRONG"], "variable_values": [999, 888]},
    }
    fitted = {"FE": {"BCC_A2": models}, "UNRELATED": {}}
    registry = {"FE": deepcopy(models), "FE-BCC_A2": "GHSERFE"}
    (inputs / "fit.json").write_text(json.dumps(fitted))
    (inputs / "registry.json").write_text(json.dumps(registry))
    db = Database()
    db.elements.update(("FE", "VA"))
    db.species.update((v.Species("FE"), v.Species("VA")))
    db.add_phase("BCC_A2", {"ihj_magnetic_structure_factor": 0.25,
                            "ihj_magnetic_afm_factor": 0}, (1, 1))
    db.add_phase_constituents("BCC_A2", [["FE"], ["VA"]])
    for kind, value in (("THETA", 1.0), ("BMAGN", 2.0), ("TC", 1000.0),
                        ("GD", 10000.0 + 5.0 * v.T)):
        expression = se.Piecewise(
            (value, se.And(v.T >= 0, v.T < 10000.0)), (0, True)
        )
        db.add_parameter(kind, "BCC_A2", (("FE",), ("VA",)), 0,
                         expression)
    db.to_file(inputs / "seed.xml")
    checks = [
        check("registry.model", "registry_model", registry_key="FE", model="einstein"),
        check("registry.theta", "registry_parameter", registry_key="FE",
              model="einstein", parameter="theta"),
        check("registry.expression", "registry_parameter", registry_key="FE",
              model="two-state", parameter="expression", value_kind="literal"),
        check("registry.alias", "registry_alias", registry_key="FE-BCC_A2",
              expected_alias="GHSERFE"),
    ]
    for label in ("plugin.stable", "consumer.stable"):
        checks.append(check(
            label, "runtime_reference", registry_key="FE", runtime_key="FE",
            runtime_name=label, builder="LCRefState.models",
            expectation_basis="existing LC model builder; synthetic offsets",
            comparison="symbolic_structure",
        ))
    checks.append(check(
        "plugin.alias", "runtime_reference", registry_key="FE-BCC_A2",
        runtime_key=["FE", "BCC_A2"], runtime_name="plugin.phase",
        builder="LCRefState.alias_0_10000",
        expectation_basis="explicit alias mask 0<T<10000.0; zero elsewhere",
        comparison="symbolic_structure",
    ))
    for kind in ("THETA", "BMAGN", "TC", "GD"):
        options = {
            "parameter_type": kind, "temperature_bounds": [0, 10000.0],
            "normalization_basis": "synthetic raw parameter convention; no scaling",
        }
        if kind == "GD":
            options["parser"] = "trusted_sympy"
        checks.append(check(f"native.{kind}", "native_parameter", **options))
    checks.extend([
        check("native.p", "native_magnetic_p",
              hint_name="ihj_magnetic_structure_factor",
              expectation_basis="synthetic named fitted p versus selected hint"),
        check("native.activation", "native_phase_hint",
              hint_name="ihj_magnetic_afm_factor", expected=0,
              expectation_basis="declared Xiong activation; not formula validation"),
        check("thermodynamics.Cp", "not_checked"),
    ])
    config = {
        "schema_version": "1.0",
        "inputs": {"fitted_parameters": "inputs/fit.json",
                   "registry": "inputs/registry.json", "seed": "inputs/seed.xml"},
        "targets": [{"id": "bcc", "phase": "BCC_A2",
                     "constituent_array": [["FE"], ["VA"]],
                     "fit_path": ["FE", "BCC_A2"]}],
        "checks": checks, "provenance": {"purpose": "synthetic test only"},
    }
    config_path = tmp_path / "audit-plan.json"
    config_path.write_text(json.dumps(config))
    tables = {
        "plugin.stable": {"FE": driver["_models"](registry["FE"])},
        "consumer.stable": {"FE": driver["_models"](registry["FE"])},
        "plugin.phase": {("FE", "BCC_A2"): driver["_alias_0_10000"]("GHSERFE")},
    }
    return config_path, config, fitted, registry, db, tables


def save_plan(bundle):
    path, config, *_ = bundle
    path.write_text(json.dumps(config))
    return path


def test_file_driver_combines_all_layers_without_modifying_sources(
    bundle, driver, tmp_path, monkeypatch
):
    path, config, _, _, _, tables = bundle
    sources = {
        source: source.read_bytes()
        for source in (path, *(path.parent / "inputs").iterdir())
    }
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    output = tmp_path / "reports" / "first"
    report = driver["audit_fe_export"](path, output, runtime_tables=tables)
    assert report["summary"]["counts"]["passed"] == 13
    assert report["summary"]["counts"]["not_checked"] == 1
    assert report["summary"]["complete"] is False
    assert report["findings"][-1]["code"] == "AUDIT_CHECK_NOT_RUN"
    assert json.loads((output / "audit.json").read_text()) == report
    assert sorted(item.name for item in output.iterdir()) == ["audit.json"]
    assert all(source.read_bytes() == content for source, content in sources.items())
    assert list(elsewhere.iterdir()) == []
    provenance = report["provenance"]
    assert provenance["configuration"]["sha256"] == hashlib.sha256(
        sources[path]
    ).hexdigest()
    for role, relative in config["inputs"].items():
        assert provenance["sources"][role]["sha256"] == hashlib.sha256(
            sources[path.parent / relative]
        ).hexdigest()
    assert provenance["sources"]["seed"]["format"] == "xml"
    assert provenance["versions"]["python"]
    assert "ESPEI" in provenance["versions"]
    assert provenance["declared"] == {"purpose": "synthetic test only"}
    assert str(tmp_path) not in json.dumps(report)


def test_missing_runtime_tables_remain_not_checked_not_rebuilt(
    bundle, driver, tmp_path
):
    path, *_ = bundle
    report = driver["audit_fe_export"](path, tmp_path / "report")
    runtime = [item for item in report["findings"]
               if item["check_id"].startswith(("plugin.", "consumer."))]
    assert len(runtime) == 3
    assert all(item["status"] == "not_checked" for item in runtime)
    assert all(item["code"] == "RUNTIME_INPUT_NOT_SUPPLIED" for item in runtime)
    assert report["provenance"]["runtime_tables_supplied"] == []


def test_stale_consumer_is_visible(bundle, driver, tmp_path):
    path, _, _, _, _, tables = bundle
    tables["consumer.stable"]["FE"] = se.Integer(999)
    report = driver["audit_fe_export"](path, tmp_path / "report", runtime_tables=tables)
    findings = {item["check_id"]: item for item in report["findings"]}
    assert findings["plugin.stable"]["status"] == "passed"
    assert findings["consumer.stable"]["status"] == "failed"
    assert report["summary"]["status"] == "failed"
    assert report["summary"]["complete"] is False


def test_reports_are_reproducible_without_output_paths_or_timestamps(
    bundle, driver, tmp_path
):
    path, *_ = bundle
    first = driver["audit_fe_export"](path, tmp_path / "first")
    second = driver["audit_fe_export"](path, tmp_path / "second")
    assert first == second


@pytest.mark.parametrize("tolerance,status", [
    (None, "passed"), (1e-8, "passed"), (0, "failed"), (1e-16, "failed"),
])
def test_seed_rounding_respects_default_and_explicit_relative_tolerance(
    bundle, driver, tmp_path, tolerance, status
):
    path, config, fitted, registry, seed, tables = bundle
    if tolerance is not None:
        spec = next(item for item in config["checks"]
                    if item["check_id"] == "native.THETA")
        spec["options"]["relative_tolerance"] = tolerance
    fitted["FE"]["BCC_A2"]["einstein"]["theta"][0] = 300.0
    registry["FE"]["einstein"]["theta"][0] = 300.0
    for name, data in (("fit.json", fitted), ("registry.json", registry)):
        (path.parent / "inputs" / name).write_text(json.dumps(data))
    seed._parameters.update(
        {"parameter": se.Piecewise(
            (round(math.log(300.0), 12), se.And(v.T >= 0, v.T < 10000.0)), (0, True)
        )}, lambda row: row["parameter_type"] == "THETA",
    )
    seed.to_file(path.parent / "inputs" / "seed.xml", if_exists="overwrite")
    report = driver["audit_fe_export"](
        save_plan(bundle), tmp_path / "report", runtime_tables=tables
    )
    result = next(row for row in report["findings"]
                  if row["check_id"] == "native.THETA")
    assert result["status"] == status
    assert result["code"] == (
        "NATIVE_PARAMETER_MATCH" if status == "passed" else "NATIVE_PARAMETER_MISMATCH"
    )
    assert result["evidence"]["comparison"] == "representation_normalized"
    assert result["evidence"]["relative_tolerance"] == (
        1e-8 if tolerance is None else tolerance
    )
    assert result["evidence"]["absolute_tolerance"] == 0


def test_file_plan_can_normalize_native_and_runtime_representations(
    bundle, driver, tmp_path
):
    _, config, _, _, _, tables = bundle
    native = deepcopy(next(item for item in config["checks"]
                           if item["check_id"] == "native.BMAGN"))
    native["options"]["temperature_bounds"] = [0, 10000]
    native["options"]["comparison"] = "representation_normalized"
    runtime = deepcopy(next(item for item in config["checks"]
                            if item["check_id"] == "plugin.alias"))
    runtime["options"]["comparison"] = "representation_normalized"
    tables["plugin.phase"][("FE", "BCC_A2")] = se.Piecewise(
        (se.Symbol("GHSERFE"), se.And(v.T > 0, v.T < 10000)), (0, True)
    )
    config["checks"] = [native, runtime]
    report = driver["audit_fe_export"](
        save_plan(bundle), tmp_path / "normalized", runtime_tables=tables
    )
    assert report["summary"]["status"] == "passed"
    assert all(not item["evidence"]["raw_structure_equal"]
               for item in report["findings"])
    assert all(item["evidence"]["comparison"] == "representation_normalized"
               for item in report["findings"])
    native["options"]["comparison"] = "symbolic_structure"
    runtime["options"]["comparison"] = "symbolic_structure"
    strict = driver["audit_fe_export"](
        save_plan(bundle), tmp_path / "strict", runtime_tables=tables
    )
    assert strict["summary"]["counts"]["failed"] == 2


def test_tdb_seed_is_loaded_from_the_hashed_snapshot(bundle, driver, tmp_path):
    path, config, fitted, _, seed, _ = bundle
    config["inputs"]["seed"] = "inputs/seed.tdb"
    config["checks"] = [check(
        "native.BMAGN", "native_parameter", parameter_type="BMAGN",
        temperature_bounds=[0, 10000.0], normalization_basis="synthetic raw beta",
    )]
    seed.to_file(path.parent / "inputs" / "seed.tdb")
    report = driver["audit_fe_export"](save_plan(bundle), tmp_path / "report")
    assert report["provenance"]["sources"]["seed"]["format"] == "tdb"
    assert report["scope"][0]["check_id"] == "native.BMAGN"
    direct = run_endmember_audit(
        config, fitted_parameters=fitted,
        seed=Database(path.parent / "inputs" / "seed.tdb"),
    )
    assert report["findings"] == direct["findings"]


def test_example_plan_is_an_explicit_incomplete_scope_without_live_inputs(
    driver, tmp_path
):
    example = EXAMPLES / "audit_export.example.json"
    report = driver["audit_fe_export"](example, tmp_path / "report")
    assert report["summary"]["status"] == "incomplete"
    assert report["summary"]["counts"]["passed"] == 0
    assert all(row["status"] == "not_checked" for row in report["findings"])


def test_bcc_draft_schema_without_loading_its_live_sources(driver):
    config = json.loads(DRAFT.read_text())
    driver["_validate_fe"](config)
    def unexpected(entry):
        pytest.fail("Draft schema validation must not build a live expectation.")
    report = run_endmember_audit(
        config, builders={"LCRefState.models": unexpected,
                          "LCRefState.alias_0_10000": unexpected},
    )
    assert report["summary"]["checks_planned"] == 39
    assert report["summary"]["counts"]["not_checked"] == 39
    assert report["summary"]["complete"] is False
    assert report["scope"][0]["target"] == {
        "phase": "BCC_A2", "constituent_array": [["FE"], ["VA"]],
    }


def test_bcc_draft_identifies_user_selected_inputs_with_relative_paths():
    config = json.loads(DRAFT.read_text())
    repository = Path(__file__).resolve().parents[2]
    inputs = config["inputs"]
    assert all(not Path(path).is_absolute() for path in inputs.values())
    assert (DRAFT.parent / inputs["fitted_parameters"]).resolve() == (
        SCRIPT.parent / "_fitted_params.json"
    )
    assert (DRAFT.parent / inputs["seed"]).resolve() == (
        repository / "libreCalphad/databases/LC-steels-thermo.xml"
    )
    assert (DRAFT.parent / inputs["registry"]).resolve() == (
        repository.parent / "librecalphad-refstates/LCRefstates.json"
    )
    assert config["targets"] == [{
        "id": "fe-bcc", "phase": "BCC_A2",
        "constituent_array": [["FE"], ["VA"]], "fit_path": ["FE", "BCC_A2"],
    }]


def test_bcc_draft_declares_named_values_runtime_bindings_and_pending_checks():
    config = json.loads(DRAFT.read_text())
    specs = config["checks"]
    assert {spec["options"]["model"] for spec in specs
            if spec["kind"] == "registry_model"} == {
        "einstein", "melt", "offset", "symbolic_LT", "xiong",
    }
    named = {(spec["options"]["model"], spec["options"]["parameter"])
             for spec in specs if spec["kind"] == "registry_parameter"}
    expected = {
        "einstein": ("theta",),
        "melt": (
            "T_melt", "liquid_Cp", "a", "b", "c", "solid_enthalpy", "solid_entropy"
        ),
        "offset": ("HM", "SM"),
        "symbolic_LT": ("a", "b", "expression", "temp_bounds"),
        "xiong": ("beta", "p", "Tc"),
    }
    assert named == {
        (model, name) for model, names in expected.items() for name in names
    }
    literal = {spec["options"]["parameter"] for spec in specs
               if spec["kind"] == "registry_parameter"
               and spec["options"].get("value_kind") == "literal"}
    assert literal == {"expression", "temp_bounds"}
    runtime = [spec["options"] for spec in specs if spec["kind"] == "runtime_reference"]
    assert {options["runtime_name"] for options in runtime} == {
        "plugin.stable", "plugin.phase", "consumer.stable", "consumer.phase",
    }
    native = [spec["options"] for spec in specs if spec["kind"] == "native_parameter"]
    assert {options["parameter_type"] for options in native} == {"THETA", "BMAGN", "TC"}
    assert all(options["temperature_bounds"] == [0, 10000] for options in native)
    assert all(options["relative_tolerance"] == 1e-8 for options in native)
    assert all("DRAFT" in options["normalization_basis"] for options in native)
    assert all(not options.get("forbidden_parameter_types", []) for options in native)
    pending = {spec["check_id"] for spec in specs if spec["kind"] == "not_checked"}
    assert pending == set(config["provenance"]["pending_checks"])
    assert pending == {
        "thermodynamics.Cp", "thermodynamics.normalization",
        "thermodynamics.reference_convention", "seed.reference_state_entries",
        "native.magnetic_formula", "native.unmodeled_parameter_inventory",
        "fit.acceptance",
    }


def test_documented_example_cli_reports_incomplete_without_modifying_plan(
    driver, tmp_path, capsys, monkeypatch
):
    example = EXAMPLES / "audit_export.example.json"
    original = example.read_bytes()
    output = tmp_path / "example-run"
    guide = (EXAMPLES / "README.md").read_text()
    snippet = re.search(r"```sh\n(.*?)\n```", guide, flags=re.DOTALL).group(1)
    command = shlex.split(snippet.replace("\\\n", ""))
    repository = Path(__file__).resolve().parents[2]
    assert command[0] == "python"
    assert (repository / command[1]).resolve() == SCRIPT
    args = command[2:]
    assert (repository / args[args.index("--config") + 1]).resolve() == example
    args[args.index("--output-dir") + 1] = str(output)
    monkeypatch.chdir(repository)
    code = driver["main"](args)
    assert code == 1
    assert capsys.readouterr().out.startswith("incomplete:")
    report = json.loads((output / "audit.json").read_text())
    assert report["summary"]["counts"]["not_checked"] == len(report["scope"])
    assert example.read_bytes() == original


def test_user_guide_covers_current_check_kinds_and_example():
    guide = (EXAMPLES / "README.md").read_text()
    for kind in {*_ADAPTERS, "not_checked"}:
        assert f"`{kind}`" in guide
    assert "[audit_export.example.json](audit_export.example.json)" in guide


def test_example_and_guide_explain_infinite_source_bounds_and_report_encoding():
    example = json.loads((EXAMPLES / "audit_export.example.json").read_text())
    spec = next(item for item in example["checks"]
                if item["check_id"] == "registry.symbolic_LT.temp_bounds")
    assert spec["kind"] == "registry_parameter"
    assert spec["options"]["parameter"] == "temp_bounds"
    assert spec["options"]["value_kind"] == "literal"
    guide = (EXAMPLES / "README.md").read_text()
    assert "[0, Infinity]" in guide
    assert '{"kind": "nonfinite", "value": "Infinity"}' in guide
    assert "NaN" in guide
    assert "native `temperature_bounds`" in guide


def test_example_and_guide_cover_normalized_and_strict_comparisons():
    example = json.loads((EXAMPLES / "audit_export.example.json").read_text())
    selected = [spec for spec in example["checks"]
                if spec["kind"] in ("runtime_reference", "native_parameter")]
    assert selected
    assert all(spec["options"]["comparison"] == "representation_normalized"
               for spec in selected)
    assert all(spec["options"]["relative_tolerance"] == 1e-8 for spec in selected)
    guide = (EXAMPLES / "README.md").read_text()
    for mode in ("representation_normalized", "symbolic_structure", "exact_text"):
        assert mode in guide
    assert "raw_structure_equal" in guide
    assert "Piecewise branches" in guide
    assert "relative_tolerance: 1e-8" in guide
    assert "no absolute tolerance" in guide


@pytest.mark.parametrize("relative", [
    "README.md", "AGENTS.md", "docs/endmember-export-audit.md",
    "docs/unary-reference-state-export.md",
    "libreCalphad/examples/endmember_export_audit/README.md",
    "libreCalphad/databases/LC-steels_validation/FE/README.md",
])
def test_audit_guidance_local_links_exist(relative):
    repository = Path(__file__).resolve().parents[2]
    path = repository / relative
    text = path.read_text()
    assert len(re.findall(r"^```", text, flags=re.MULTILINE)) % 2 == 0
    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    for target in re.findall(r"\]\(([^)]+)\)", prose):
        if target.startswith(("http://", "https://", "#")):
            continue
        assert (path.parent / target.split("#", 1)[0]).is_file(), (relative, target)


@pytest.mark.parametrize("role", ["fitted_parameters", "registry", "seed"])
def test_null_inputs_are_unavailable_but_named_missing_files_are_errors(
    bundle, driver, tmp_path, role
):
    path, config, *_ = bundle
    config["inputs"][role] = None
    report = driver["audit_fe_export"](save_plan(bundle), tmp_path / "null-report")
    assert report["summary"]["status"] != "passed"
    assert report["provenance"]["sources"][role] == {"supplied": False}
    config["inputs"][role] = "missing-input"
    with pytest.raises(FileNotFoundError, match=role):
        driver["audit_fe_export"](save_plan(bundle), tmp_path / "missing-report")
    assert not (tmp_path / "missing-report").exists()


def test_existing_output_cannot_overwrite_inputs_or_reports(bundle, driver, tmp_path):
    path, *_ = bundle
    existing = tmp_path / "report"
    existing.mkdir()
    original = existing / "audit.json"
    original.write_text("keep this report")
    for output in (existing, path.parent, path.parent / "inputs"):
        with pytest.raises(FileExistsError):
            driver["audit_fe_export"](path, output)
    assert original.read_text() == "keep this report"


def test_fe_validation_is_outside_generic_runner(bundle, driver, tmp_path):
    path, config, *_ = bundle
    config["targets"][0] |= {"phase": "B2", "constituent_array": [["AL"], ["NI"]]}
    config["checks"] = [check("future", "not_checked")]
    config["inputs"] = dict.fromkeys(config["inputs"])
    with pytest.raises(ValueError, match="FE driver"):
        driver["audit_fe_export"](save_plan(bundle), tmp_path / "fe-report")
    report = run_endmember_audit_files(path, tmp_path / "compound-report")
    assert report["scope"][0]["target"]["constituent_array"] == [["AL"], ["NI"]]
    assert report["summary"]["status"] == "incomplete"


@pytest.mark.parametrize("mutation", [
    "unknown_field", "unknown_kind", "unknown_option", "missing_option",
    "unknown_target", "duplicate_check", "duplicate_target", "unknown_builder",
    "unknown_parser", "callback_option", "schema", "bad_path",
])
def test_invalid_plans_fail_before_creating_reports(bundle, driver, tmp_path, mutation):
    path, config, *_ = bundle
    if mutation == "unknown_field":
        config["typo"] = True
    elif mutation == "unknown_kind":
        config["checks"][0]["kind"] = "regsitry_model"
    elif mutation == "unknown_option":
        config["checks"][0]["options"]["typo"] = True
    elif mutation == "missing_option":
        del config["checks"][0]["options"]["model"]
    elif mutation == "unknown_target":
        config["checks"][0]["target"] = "unknown"
    elif mutation == "duplicate_check":
        config["checks"].append(deepcopy(config["checks"][0]))
    elif mutation == "duplicate_target":
        config["targets"].append(deepcopy(config["targets"][0]))
    elif mutation == "unknown_builder":
        config["checks"][4]["options"]["builder"] = "import.this.module"
    elif mutation == "unknown_parser":
        config["checks"][10]["options"]["parser"] = "unknown"
    elif mutation == "callback_option":
        config["checks"][0]["options"]["build_expected"] = "arbitrary"
    elif mutation == "schema":
        config["schema_version"] = "0"
    else:
        config["targets"][0]["fit_path"] = "FE.BCC_A2"
    with pytest.raises(ValueError):
        driver["audit_fe_export"](save_plan(bundle), tmp_path / "report")
    assert not (tmp_path / "report").exists()


@pytest.mark.parametrize("raw", ['{"FE": {}, "FE": {}}', '{"FE": NaN}', '[]'])
def test_strict_input_json_rejects_duplicates_nonfinite_and_nonobjects(
    bundle, driver, tmp_path, raw
):
    path, *_ = bundle
    (path.parent / "inputs" / "fit.json").write_text(raw)
    with pytest.raises(ValueError):
        driver["audit_fe_export"](path, tmp_path / "report")
    assert not (tmp_path / "report").exists()


@pytest.mark.parametrize("role", ["fit", "registry"])
def test_cli_accepts_infinite_bounds_in_unselected_models(
    bundle, driver, tmp_path, capsys, role
):
    path, _, fitted, registry, *_ = bundle
    value = fitted if role == "fit" else registry
    value["UNSELECTED"] = {"symbolic": {"temp_bounds": [0, float("inf")]}}
    source = path.parent / "inputs" / f"{role}.json"
    raw = json.dumps(value).encode()
    source.write_bytes(raw)
    output = tmp_path / "report"
    assert driver["main"]([
        "--config", str(path), "--output-dir", str(output),
    ]) == 1
    assert capsys.readouterr().err == ""
    report = json.loads((output / "audit.json").read_text())
    assert report["summary"]["counts"]["passed"] == 10
    source_role = "fitted_parameters" if role == "fit" else "registry"
    assert report["provenance"]["sources"][source_role]["sha256"] == (
        hashlib.sha256(raw).hexdigest()
    )
    assert source.read_bytes() == raw
    json.dumps(report, allow_nan=False)


def test_selected_infinite_bounds_reach_comparison_and_runtime_builders(
    bundle, driver, tmp_path
):
    path, config, fitted, registry, _, tables = bundle
    model = {"expression": "a*T", "a": [2], "temp_bounds": [0, float("inf")]}
    fitted["FE"]["BCC_A2"]["symbolic"] = deepcopy(model)
    registry["FE"]["symbolic"] = deepcopy(model)
    config["checks"].append(check(
        "registry.bounds", "registry_parameter", registry_key="FE",
        model="symbolic", parameter="temp_bounds", value_kind="literal",
    ))
    for name, data in (("fit", fitted), ("registry", registry)):
        (path.parent / "inputs" / f"{name}.json").write_text(json.dumps(data))
    for label in ("plugin.stable", "consumer.stable"):
        tables[label]["FE"] = driver["_models"](registry["FE"])
    report = driver["audit_fe_export"](
        save_plan(bundle), tmp_path / "report", runtime_tables=tables
    )
    assert report["summary"]["counts"]["passed"] == 14
    bounds = report["findings"][-1]
    assert bounds["expected"] == bounds["observed"] == [
        0, {"kind": "nonfinite", "value": "Infinity"},
    ]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("role", ["fit", "registry"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_file_inputs_still_reject_nonfinite_coefficients(
    bundle, driver, tmp_path, role, value
):
    path, _, fitted, registry, *_ = bundle
    data = fitted if role == "fit" else registry
    models = data["FE"]["BCC_A2"] if role == "fit" else data["FE"]
    models["einstein"]["theta"][0] = value
    (path.parent / "inputs" / f"{role}.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="einstein.theta.*finite"):
        driver["audit_fe_export"](path, tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_configuration_does_not_accept_nonstandard_infinity_numbers(
    bundle, driver, tmp_path
):
    _, config, *_ = bundle
    config["provenance"]["invalid"] = float("inf")
    with pytest.raises(ValueError, match="finite JSON"):
        driver["audit_fe_export"](save_plan(bundle), tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_fit_path_is_explicit_and_missing_selection_stays_not_checked(
    bundle, driver, tmp_path
):
    path, config, *_ = bundle
    config["targets"][0]["fit_path"] = ["FE", "MISSING"]
    report = driver["audit_fe_export"](save_plan(bundle), tmp_path / "report")
    assert report["findings"][0]["status"] == "not_checked"
    config["targets"][0]["fit_path"] = ["FE", "BCC_A2", "einstein", "theta"]
    with pytest.raises(ValueError, match="fit_path"):
        driver["audit_fe_export"](save_plan(bundle), tmp_path / "bad-report")


def test_in_memory_runner_does_not_mutate_plan_or_load_inputs(bundle, driver):
    _, config, fitted, registry, seed, tables = bundle
    before = deepcopy(config)
    report = run_endmember_audit(
        config, fitted_parameters=fitted, registry=registry, seed=seed,
        runtime_tables=tables,
        builders={"LCRefState.models": driver["_models"],
                  "LCRefState.alias_0_10000": driver["_alias_0_10000"]},
        parsers={"trusted_sympy": driver["_trusted_sympy"]},
    )
    assert report["summary"]["counts"]["passed"] == 13
    assert config == before


def test_native_forbidden_type_lists_are_explicit_adapter_options(bundle):
    _, config, fitted, _, seed, _ = bundle
    spec = deepcopy(next(item for item in config["checks"]
                         if item["check_id"] == "native.TC"))
    spec["options"]["forbidden_parameter_types"] = ["NT"]
    config["checks"] = [spec]
    report = run_endmember_audit(config, fitted_parameters=fitted, seed=seed)
    assert report["summary"]["status"] == "passed"
    assert report["findings"][0]["evidence"]["forbidden_parameter_types"] == ["NT"]


def test_generic_runner_preserves_compound_targets_and_nested_runtime_keys():
    config = {
        "schema_version": "1.0",
        "inputs": dict.fromkeys(("fitted_parameters", "registry", "seed")),
        "targets": [], "checks": [],
    }
    runtime = {}
    for index, constituents in enumerate(([["AL"], ["NI"]], [["NI"], ["AL"]])):
        name = str(index)
        config["targets"].append({
            "id": name, "phase": "B2", "constituent_array": constituents,
            "fit_path": [],
        })
        key = ("B2", tuple(tuple(row) for row in constituents))
        runtime[key] = se.Integer(index + 1)
        config["checks"].append({
            "check_id": "runtime.reference", "target": name,
            "kind": "runtime_reference", "options": {
                "registry_key": "explicit-compound",
                "runtime_key": ["B2", constituents],
                "runtime_name": "synthetic", "builder": "constant",
                "expectation_basis": "explicit synthetic expression per endmember",
                "comparison": "symbolic_structure",
            },
        })
    report = run_endmember_audit(
        config, registry={"explicit-compound": {"value": 1}},
        runtime_tables={"synthetic": runtime},
        builders={"constant": lambda row: row["value"]},
    )
    assert report["summary"]["counts"]["passed"] == 1
    assert report["summary"]["counts"]["failed"] == 1
    assert report["findings"][0]["target"] != report["findings"][1]["target"]


def test_duplicate_plan_is_rejected_before_invoking_registered_callbacks(bundle):
    _, config, _, registry, _, tables = bundle
    item = deepcopy(config["checks"][4])
    config["checks"] = [item, deepcopy(item)]
    def unexpected(entry):
        pytest.fail("No callback should run before the plan is validated.")
    with pytest.raises(ValueError, match="duplicate"):
        run_endmember_audit(
            config, registry=registry, runtime_tables=tables,
            builders={"LCRefState.models": unexpected},
        )


@pytest.mark.parametrize("keyword,value", [
    ("builders", []), ("parsers", []), ("runtime_tables", []),
    ("runtime_tables", {"table": []}), ("runtime_tables", {"": {}}),
])
def test_invalid_callback_and_runtime_bindings_are_rejected(bundle, keyword, value):
    _, config, *_ = bundle
    config["checks"] = [config["checks"][0]]
    with pytest.raises((TypeError, ValueError)):
        run_endmember_audit(config, **{keyword: value})


def test_empty_plan_never_passes(bundle, driver, tmp_path):
    _, config, *_ = bundle
    config["checks"] = []
    report = driver["audit_fe_export"](save_plan(bundle), tmp_path / "report")
    assert report["summary"]["status"] == "not_checked"
    assert report["summary"]["complete"] is False


@pytest.mark.parametrize("status", ["incomplete", "passed", "failed"])
def test_cli_exit_codes_are_declared_scope_outcomes_not_approval(
    bundle, driver, tmp_path, capsys, status
):
    path, config, *_ = bundle
    if status != "incomplete":
        config["checks"] = [config["checks"][0]]
    if status == "failed":
        config["checks"][0]["options"]["registry_key"] = "MISSING"
    code = driver["main"](["--config", str(save_plan(bundle)),
                           "--output-dir", str(tmp_path / "report")])
    assert code == (0 if status == "passed" else 1)
    output = capsys.readouterr().out
    assert output.startswith(status)
    assert "no thermodynamic validation or approval" in output


def test_cli_configuration_errors_exit_two_without_report(bundle, driver, tmp_path):
    path, config, *_ = bundle
    config["checks"][0]["options"]["typo"] = 1
    with pytest.raises(SystemExit) as exc:
        driver["main"](["--config", str(save_plan(bundle)),
                        "--output-dir", str(tmp_path / "report")])
    assert exc.value.code == 2
    assert not (tmp_path / "report").exists()


def test_cli_null_inputs_do_not_discover_plugins(tmp_path):
    config = {
        "schema_version": "1.0",
        "inputs": dict.fromkeys(("fitted_parameters", "registry", "seed")),
        "targets": [{"id": "bcc", "phase": "BCC_A2",
                     "constituent_array": [["FE"], ["VA"]], "fit_path": []}],
        "checks": [check(
            "runtime.plugin", "runtime_reference", registry_key="FE",
            runtime_key="FE", runtime_name="plugin.stable",
            builder="LCRefState.models", expectation_basis="explicit test builder",
            comparison="symbolic_structure",
        )],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(config))
    repository = Path(__file__).resolve().parents[2]
    script = f"""
import importlib.abc
import runpy
import sys
sys.path.insert(0, {str(repository)!r})
class BlockPlugins(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('espei', 'refstate', 'pycalphad'):
            raise AssertionError('unexpected automatic import: ' + fullname)
sys.meta_path.insert(0, BlockPlugins())
args = ['--config', {str(path)!r}, '--output-dir', {str(tmp_path / 'report')!r}]
sys.argv = [{str(SCRIPT)!r}, *args]
runpy.run_path({str(SCRIPT)!r}, run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-B", "-S", "-c", script],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    assert (tmp_path / "report" / "audit.json").exists()
