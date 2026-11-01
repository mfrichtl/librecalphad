"""Candidate contracts require neither a numerical fitter nor a live assessment."""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import subprocess
import sys

from libreCalphad.fitting import CandidateFit, FitObjective, OptimizerDiagnostics
import pytest


@pytest.fixture
def objective():
    return FitObjective(
        name="relative_residual_norm",
        definition="L2 relative-residual norm; equal weights; observed values nonzero",
        units="dimensionless",
    )


@pytest.fixture
def optimizer():
    return OptimizerDiagnostics(
        performed=True, success=True, status=0, message="Converged.",
        method="Nelder-Mead", iterations=10, evaluations=20,
    )


@pytest.fixture
def candidate(objective, optimizer):
    return CandidateFit(
        coefficients={"einstein": {"theta": 300.0}, "xiong": {"p": 0.37}},
        objective=objective, objective_value=0.1, optimizer=optimizer,
        predictions=[20.0, 25.0],
        provenance={
            "target": {"phase": "BCC_A2", "constituent_array": [["FE"], ["VA"]]},
            "conditions": {"T": [300.0, 600.0], "P": 101325},
            "dataset_ids": ["synthetic-cpm"],
            "model_configuration": {"einstein": {"theta": [250, "fit"]}},
        },
    )


def all_fixed():
    return OptimizerDiagnostics(
        performed=False, success=None, status=None, message="All parameters fixed.",
        method=None, iterations=0, evaluations=1,
    )


@pytest.mark.parametrize("success,outcome", [
    (True, "converged"), (False, "not_converged"),
])
def test_optimizer_outcome_is_not_numerical_validity_or_acceptance(
    candidate, success, outcome
):
    diagnostic = replace(
        candidate.optimizer, success=success, status=0 if success else 2,
        message="Converged." if success else "Iteration limit.",
    )
    result = replace(candidate, optimizer=diagnostic)
    assert result.outcome == outcome
    assert result.numerically_valid
    assert result.numerical_issues == ()
    assert result.optimizer == diagnostic
    assert result.objective_value == 0.1
    snapshot = result.to_dict()
    assert "approved" not in snapshot
    assert "accepted" not in snapshot
    assert "eligible_for_export" not in snapshot


def test_fixed_evaluation_is_not_reported_as_optimizer_convergence(candidate):
    result = replace(candidate, optimizer=all_fixed())
    assert result.outcome == "not_optimized"
    assert result.numerically_valid
    assert result.optimizer.success is None
    assert result.to_dict()["optimizer"]["evaluations"] == 1


def test_unknown_optimizer_counts_are_preserved(candidate):
    diagnostic = replace(
        candidate.optimizer, status=None, iterations=None, evaluations=None
    )
    result = replace(candidate, optimizer=diagnostic)
    assert result.outcome == "converged"
    assert result.to_dict()["optimizer"]["status"] is None
    assert result.to_dict()["optimizer"]["iterations"] is None
    assert result.to_dict()["optimizer"]["evaluations"] is None
    assert "model_evaluations" not in result.to_dict()["optimizer"]


def test_model_evaluations_are_optional_and_distinct_from_reported_counts(optimizer):
    old_snapshot = optimizer.to_dict()
    assert "model_evaluations" not in old_snapshot
    assert OptimizerDiagnostics(**old_snapshot).model_evaluations is None
    assert OptimizerDiagnostics(**old_snapshot).to_dict() == old_snapshot
    measured = replace(optimizer, model_evaluations=23)
    assert measured.evaluations == 20
    assert measured.to_dict()["model_evaluations"] == 23
    assert OptimizerDiagnostics(**measured.to_dict()) == measured


@pytest.mark.parametrize("success", [True, False, None])
@pytest.mark.parametrize("location", ["coefficient", "objective", "prediction"])
@pytest.mark.parametrize("value,label", [
    (float("nan"), "NaN"), (float("inf"), "Infinity"),
    (float("-inf"), "-Infinity"),
])
def test_nonfinite_numbers_are_retained_but_override_optimizer_outcomes(
    candidate, success, location, value, label
):
    diagnostic = all_fixed() if success is None else replace(
        candidate.optimizer, success=success
    )
    options = {"optimizer": diagnostic}
    if location == "coefficient":
        options["coefficients"] = {"einstein": {"theta": value}}
    elif location == "objective":
        options["objective_value"] = value
    else:
        options["predictions"] = [value]
    result = replace(candidate, **options)
    assert result.outcome == "invalid"
    assert not result.numerically_valid
    assert len(result.numerical_issues) == 1
    assert result.optimizer.success is success
    snapshot = result.to_dict()
    expected = {"kind": "nonfinite", "value": label}
    if location == "coefficient":
        observed = snapshot["coefficients"]["einstein"]["theta"]
    elif location == "objective":
        observed = snapshot["objective"]["value"]
    else:
        observed = snapshot["predictions"][0]
    assert observed == expected
    json.dumps(snapshot, allow_nan=False)


def test_all_numerical_issues_are_recorded(candidate):
    result = replace(
        candidate, coefficients={"model": {"a": float("nan"), "b": float("inf")}},
        objective_value=float("-inf"), predictions=[float("nan"), float("inf")],
    )
    assert result.numerical_issues == (
        "coefficients.model.a is nonfinite.", "coefficients.model.b is nonfinite.",
        "objective_value is nonfinite.", "predictions[0] is nonfinite.",
        "predictions[1] is nonfinite.",
    )


@pytest.mark.parametrize("diagnostic", [None, all_fixed()])
def test_empty_predictions_never_establish_validity(candidate, diagnostic):
    options = {} if diagnostic is None else {"optimizer": diagnostic}
    result = replace(candidate, predictions=[], **options)
    assert result.outcome == "invalid"
    assert result.numerical_issues == ("No predictions were supplied.",)


def test_no_objective_acceptance_threshold_or_status_code_convention(candidate):
    result = replace(
        candidate, objective_value=1e30,
        optimizer=replace(candidate.optimizer, status=42),
    )
    assert result.outcome == "converged"
    assert result.objective_value == 1e30
    assert result.optimizer.status == 42


def test_snapshots_and_input_objects_cannot_change_the_candidate(candidate):
    coefficients = {"model": {"a": 1.0}}
    predictions = [1.0]
    provenance = {"data": [{"id": "synthetic"}]}
    result = replace(
        candidate, coefficients=coefficients, predictions=predictions,
        provenance=provenance,
    )
    before = result.to_dict()
    coefficients["model"]["a"] = float("nan")
    predictions.clear()
    provenance["data"][0]["id"] = "changed"
    snapshot = result.to_dict()
    snapshot["coefficients"]["model"]["a"] = 99
    snapshot["predictions"].clear()
    snapshot["provenance"]["data"][0]["id"] = "changed"
    assert result.to_dict() == before
    with pytest.raises(FrozenInstanceError):
        result.outcome = "invalid"
    with pytest.raises(TypeError):
        result.coefficients["model"]["a"] = 99
    with pytest.raises(TypeError):
        result.provenance["data"][0]["id"] = "changed"
    with pytest.raises(FrozenInstanceError):
        result.optimizer.success = False
    with pytest.raises(FrozenInstanceError):
        result.objective.name = "changed"
    with pytest.raises(ValueError, match="init=False"):
        replace(result, outcome="invalid")


def test_snapshot_contract_and_compound_provenance(candidate):
    provenance = {
        "target": {"phase": "B2", "constituent_array": [["AL"], ["NI"]]},
        "normalization_basis": "J/mol of declared endmember formula",
        "temp_bounds": [0, {"kind": "nonfinite", "value": "Infinity"}],
    }
    result = replace(candidate, provenance=provenance)
    snapshot = result.to_dict()
    assert snapshot == {
        "schema_version": "1.0",
        "coefficients": {"einstein": {"theta": 300.0}, "xiong": {"p": 0.37}},
        "objective": {**candidate.objective.to_dict(), "value": 0.1},
        "optimizer": candidate.optimizer.to_dict(),
        "predictions": [20.0, 25.0], "provenance": provenance,
        "outcome": "converged", "numerically_valid": True, "numerical_issues": [],
    }
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == snapshot


@pytest.mark.parametrize("value", [0, -1.0, 10**400])
def test_finite_values_are_not_subject_to_physical_constraints(candidate, value):
    result = replace(candidate, coefficients={"model": {"a": value}})
    assert result.numerically_valid
    assert result.to_dict()["coefficients"]["model"]["a"] == value


def test_models_without_coefficients_are_allowed(candidate):
    # A constant expression may have no named coefficients.
    assert replace(candidate, coefficients={"constant": {}}).numerically_valid


@pytest.mark.parametrize("field", ["name", "definition", "units"])
@pytest.mark.parametrize("value", [None, "", " ", 1])
def test_objective_requires_explicit_definition(objective, field, value):
    with pytest.raises(ValueError, match=field):
        replace(objective, **{field: value})


@pytest.mark.parametrize("field,value", [
    ("performed", 1), ("success", None), ("success", 1),
    ("status", True), ("status", 1.0), ("method", None), ("method", ""),
    ("message", ""), ("iterations", -1), ("iterations", True),
    ("evaluations", 1.0), ("evaluations", -1),
    ("model_evaluations", True), ("model_evaluations", -1),
    ("model_evaluations", 1.0), ("model_evaluations", float("inf")),
])
def test_malformed_optimizer_diagnostics_are_rejected(optimizer, field, value):
    with pytest.raises((TypeError, ValueError)):
        replace(optimizer, **{field: value})


@pytest.mark.parametrize("field,value", [
    ("success", True), ("success", False), ("status", 0),
    ("method", "Nelder-Mead"), ("iterations", 1),
])
def test_no_optimization_cannot_claim_optimizer_results(field, value):
    with pytest.raises(ValueError):
        replace(all_fixed(), **{field: value})


@pytest.mark.parametrize("field,value", [
    ("coefficients", {}), ("coefficients", None),
    ("coefficients", {"": {"a": 1}}), ("coefficients", {"model": []}),
    ("coefficients", {"model": {"": 1}}),
    ("coefficients", {"model": {"a": [300, "fit", 0]}}),
    ("coefficients", {"model": {"a": True}}),
    ("objective", {}), ("objective_value", "0.1"), ("objective_value", True),
    ("optimizer", {}), ("predictions", None), ("predictions", "1,2"),
    ("predictions", [[1]]), ("predictions", [True]), ("provenance", []),
])
def test_malformed_candidates_are_rejected(candidate, field, value):
    with pytest.raises((TypeError, ValueError)):
        replace(candidate, **{field: value})


@pytest.mark.parametrize("value", [
    {1: "bad key"}, {"nested": {1: "bad key"}}, {"value": float("inf")},
    {"value": float("nan")}, {"value": Path("input.json")}, {"value": object()},
])
def test_provenance_requires_explicit_finite_json_values(candidate, value):
    with pytest.raises((TypeError, ValueError)):
        replace(candidate, provenance=value)


def test_provenance_cycles_are_rejected_but_shared_children_are_allowed(candidate):
    cycle = {}
    cycle["self"] = cycle
    with pytest.raises(ValueError, match="cycles"):
        replace(candidate, provenance=cycle)
    shared = ["same input"]
    result = replace(candidate, provenance={"a": shared, "b": shared})
    assert result.to_dict()["provenance"] == {"a": shared, "b": shared}


def test_import_does_not_load_scientific_engines_or_plugins(tmp_path):
    subprocess.run(
        [sys.executable, "-B", "-c", "\n".join([
            "import sys",
            "sys.path.insert(0, sys.argv[1])",
            "from libreCalphad.fitting import CandidateFit",
            "assert not {'espei', 'pycalphad', 'refstate', 'numpy', 'scipy'} "
            ".intersection(sys.modules)",
        ]), str(Path(__file__).resolve().parents[2])],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )


def test_documented_candidate_example():
    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs/candidate-fitting.md").read_text()
    example = guide.split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {}
    exec(compile(example, "candidate-fitting-example", "exec"), namespace)
    assert namespace["candidate"].outcome == "not_converged"
    json.dumps(namespace["candidate"].to_dict(), allow_nan=False)
