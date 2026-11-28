"""Isolated candidate fits preserve the legacy numerical algorithm without export."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

from libreCalphad.fitting import fit_heat_capacity_candidate
from libreCalphad.models import heat_capacity as hc
import numpy as np
import pandas as pd
from pycalphad import variables as v
import pytest
from scipy.optimize import OptimizeResult


BASIS = "J/mol/K on the supplied measurement basis"


@pytest.fixture
def data():
    temperatures = np.array([600.0, 0.0, 300.0, 1200.0])
    return pd.DataFrame({
        "temperature": temperatures,
        "Cp": hc._einstein_Cp(temperatures, theta=300),
        "reference": "synthetic Einstein",
    })


def candidate(data, models, **kwargs):
    return fit_heat_capacity_candidate(
        data, models, normalization_basis=BASIS, **kwargs
    )


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("espei_format", [False, True])
def test_candidate_matches_legacy_fit_and_preserves_inputs(data, fixed, espei_format):
    if espei_format:
        data = [{
            "output": "CPM", "conditions": {"T": data["temperature"].tolist()},
            "values": [[data["Cp"].tolist()]], "reference": "synthetic Einstein",
            "components": ["AL", "NI"], "phases": ["B2"],
        }]
    models = {"einstein": {"theta": [300, "fix"] if fixed else [250, "fit"]}}
    before_data, before_models = deepcopy(data), deepcopy(models)
    raw_result, fitted = hc.fit_heat_capacity(data, models)
    result = candidate(data, models, provenance={"dataset_ids": ["synthetic"]})
    assert result.outcome == ("not_optimized" if fixed else "converged")
    assert result.coefficients["einstein"]["theta"] == fitted["einstein"]["theta"][0]
    assert result.objective_value == (raw_result if fixed else raw_result.fun)
    evaluation = result.provenance["evaluation"]
    assert evaluation["recomputed_objective"] == result.objective_value
    np.testing.assert_allclose(
        result.predictions,
        hc._einstein_Cp(np.array(evaluation["temperature"]), theta=300), rtol=1e-6,
    )
    assert evaluation["temperature"] == (0.0, 300.0, 600.0, 1200.0)
    assert evaluation["synthetic"] == (False,) * 4
    assert evaluation["status"] == "evaluated"
    assert result.provenance["caller"]["dataset_ids"] == ("synthetic",)
    assert result.provenance["normalization_basis"] == BASIS
    assert result.provenance["gas_constant_J_per_mol_K"] == float(v.R)
    assert models == before_models
    if espei_format:
        assert data == before_data
    else:
        pd.testing.assert_frame_equal(data, before_data)
    json.dumps(result.to_dict(), allow_nan=False)


def test_optimizer_defaults_and_nonconvergence_are_preserved(data, monkeypatch):
    calls = []

    def minimize(fun, *, x0, args, bounds, method, options):
        calls.append((list(x0), bounds, method, options))
        x = np.array([275.0])
        return OptimizeResult(
            x=x, fun=fun(x, args), success=False, status=2,
            message="Maximum number of iterations has been exceeded.",
            nit=200, nfev=900,
        )

    monkeypatch.setattr(hc, "minimize", minimize)
    result = candidate(data, {"einstein": {"theta": [250, "fit"]}})
    assert calls == [([250], ((0, 2500),), "nelder-mead", {
        "adaptive": False, "maxiter": 200,
    })]
    assert result.outcome == "not_converged"
    assert result.numerically_valid
    assert result.coefficients == {"einstein": {"theta": 275.0}}
    assert result.optimizer.status == 2
    assert result.optimizer.iterations == 200
    assert result.optimizer.evaluations == 900
    assert result.optimizer.model_evaluations == 1
    settings = result.provenance["optimizer_settings"]
    assert settings["method"] == "nelder-mead"
    assert settings["options"] == {"adaptive": False, "maxiter": 200}
    assert result.provenance["evaluation"]["recomputed_objective"] == (
        result.objective_value
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("location", ["coefficient", "objective"])
def test_nonfinite_optimizer_results_are_retained(data, monkeypatch, value, location):
    def minimize(*args, **kwargs):
        return OptimizeResult(
            x=np.array([value if location == "coefficient" else 300.0]),
            fun=value if location == "objective" else 0.0,
            success=True, status=0, message="Reported success.", nit=1, nfev=1,
        )

    monkeypatch.setattr(hc, "minimize", minimize)
    result = candidate(data, {"einstein": {"theta": [250, "fit"]}})
    assert result.outcome == "invalid"
    assert result.optimizer.success is True
    if location == "coefficient":
        assert result.predictions == ()
        assert result.provenance["evaluation"]["status"] == (
            "not_evaluated_nonfinite_coefficients"
        )
        assert result.provenance["evaluation"]["recomputed_objective"] is None
    else:
        assert np.all(np.isfinite(result.predictions))
    json.dumps(result.to_dict(), allow_nan=False)


def test_nonfinite_predictions_remain_invalid(data, monkeypatch):
    monkeypatch.setattr(
        hc, "_evaluate_heat_capacity",
        lambda x, args: np.full(len(args["Cp_array"]), np.nan),
    )
    result = candidate(data, {"einstein": {"theta": [300, "fix"]}})
    assert result.outcome == "invalid"
    assert result.optimizer.success is None
    assert np.all(np.isnan(result.predictions))
    assert np.isinf(result.objective_value)
    json.dumps(result.to_dict(), allow_nan=False)


def test_nonfinite_observations_keep_the_invalid_objective(data):
    data.loc[0, "Cp"] = np.nan
    result = candidate(data, {"einstein": {"theta": [300, "fix"]}})
    assert result.outcome == "invalid"
    assert np.isinf(result.objective_value)
    assert np.all(np.isfinite(result.predictions))
    json.dumps(result.to_dict(), allow_nan=False)


def test_observed_zero_constraint_is_unchanged(data):
    data.loc[data["temperature"] == 300, "Cp"] = 0
    result = candidate(data, {"einstein": {"theta": [300, "fix"]}})
    assert result.outcome == "invalid"
    assert np.isinf(result.objective_value)
    assert np.all(np.isfinite(result.predictions))
    assert result.optimizer.performed is False


def melt_models():
    return {
        "einstein": {"theta": [300, "fix"]},
        "symbolic_LT": {
            "expression": "a*T", "a": [0.01, "fix"], "temp_bounds": [0, 1000],
        },
        "melt": {
            "T_melt": [1000, "fix"], "liquid_Cp": [46, "fix"],
            "a": [19, "fit"], "b": [1e19, "fix"], "c": [0, "fix"],
        },
    }


def test_melt_objective_rows_masks_and_duplicate_target_are_preserved():
    data = pd.DataFrame({
        "temperature": [100.0, 1000.0, 1200.0], "Cp": [20.0, 40.0, 50.0],
        "reference": "synthetic",
    })
    models = melt_models()
    raw, _ = hc.fit_heat_capacity(data, models)
    result = candidate(data, models)
    evaluation = result.provenance["evaluation"]
    assert result.outcome == "not_optimized"  # liquid_Cp fixes melt.a in the backend
    assert result.coefficients["melt"]["a"] == 46 - 3 * hc.R
    assert result.objective_value == raw
    assert evaluation["recomputed_objective"] == raw
    assert evaluation["retained_experimental_points"] == 2
    assert evaluation["synthetic_points"] == 11
    assert evaluation["synthetic"] == (False, False) + (True,) * 11
    assert evaluation["temperature"] == (
        100.0, 1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0,
        1150.0, 1250.0, 1350.0, 1450.0, 1550.0, 1550.0,
    )
    np.testing.assert_allclose(
        evaluation["observed_Cp"], [20, 40, 41.2, 42.4, 43.6, 44.8] + [46] * 7
    )
    temperature = np.array(evaluation["temperature"])
    expected = hc._einstein_Cp(temperature, theta=300)
    expected[:2] += 0.01 * temperature[:2]
    expected[2:] += hc._melt_Cp(
        temperature[2:], T_melt=1000, a=46-3*hc.R, b=1e19, c=0
    )
    np.testing.assert_array_equal(result.predictions, expected)
    assert result.provenance["input_data"]["rows"][2]["temperature"] == 1200
    assert result.provenance["model_configuration"]["melt"]["a"] == (19, "fit")


def test_melt_preprocessing_uses_initial_not_fitted_cutoff(monkeypatch):
    models = melt_models()
    models["melt"]["T_melt"] = [1000, "fit"]
    data = pd.DataFrame({"temperature": [500.0, 1050.0], "Cp": [30.0, 40.0]})

    def minimize(fun, *, x0, args, **kwargs):
        x = np.array([1100.0])
        return OptimizeResult(
            x=x, fun=fun(x, args), success=False, status=2,
            message="Iteration limit.", nit=200, nfev=500,
        )

    monkeypatch.setattr(hc, "minimize", minimize)
    result = candidate(data, models)
    assert result.coefficients["melt"]["T_melt"] == 1100
    assert result.provenance["evaluation"]["retained_experimental_points"] == 1
    assert result.provenance["evaluation"]["temperature"][:2] == (500, 1010)
    assert result.provenance["evaluation"]["recomputed_objective"] == (
        result.objective_value
    )


def test_symbolic_coefficients_ignore_caches_and_infinite_bounds_are_evidence():
    data = pd.DataFrame({"temperature": [300.0, 600.0], "Cp": [3.0, 6.0]})
    models = {"symbolic_LT": {
        "expression": "a*T", "a": [0.01, "fix"],
        "temp_bounds": [0, np.inf], "variable_values": [-999.0],
    }}
    result = candidate(data, models)
    assert result.coefficients == {"symbolic_LT": {"a": 0.01}}
    assert result.predictions == (3.0, 6.0)
    assert result.objective_value == 0
    bound = result.provenance["model_configuration"]["symbolic_LT"]["temp_bounds"][1]
    assert bound == {
        "kind": "nonfinite", "value": "Infinity",
    }
    assert "variable_values" not in result.coefficients["symbolic_LT"]
    json.dumps(result.to_dict(), allow_nan=False)


def test_symbolic_scientific_inputs_and_metadata_are_converted_explicitly():
    import symengine as se

    t, a = se.symbols("T a")
    data = pd.DataFrame({"temperature": [300.0, 600.0], "Cp": [3.0, 6.0]})
    models = {"symbolic": {"expression": a*t, "a": [np.float64(0.01), "fix"]}}
    metadata = {"weights": np.array([1., 1.]), "count": np.int64(2)}
    result = candidate(data, models, provenance=metadata)
    assert result.coefficients == {"symbolic": {"a": 0.01}}
    assert result.predictions == (3., 6.)
    assert result.provenance["caller"]["weights"] == (1., 1.)
    assert result.provenance["caller"]["count"] == 2
    assert result.provenance["model_configuration"]["symbolic"]["expression"] == "T*a"
    assert models["symbolic"]["expression"] == a*t
    json.dumps(result.to_dict(), allow_nan=False)


def test_sympy_expression_uses_named_coefficients():
    import sympy as sp

    t, a, b = sp.symbols("T a b")
    data = pd.DataFrame({"temperature": [300., 600.], "Cp": [3., 6.]})
    models = {"symbolic": {
        "expression": a*t + b*t**2, "a": [0.01, "fix"], "b": [1e-5, "fix"],
    }}
    raw, _ = hc.fit_heat_capacity(data, models)
    result = candidate(data, models)
    expected = 0.01 * data["temperature"] + 1e-5 * data["temperature"]**2
    np.testing.assert_allclose(result.predictions, expected)
    assert result.outcome == "not_optimized"
    assert result.objective_value == pytest.approx(raw)
    assert result.provenance["evaluation"]["recomputed_objective"] == pytest.approx(raw)


def test_bcc_like_magnetic_model_keeps_fixed_p_and_melt_mask():
    models = melt_models()
    models["xiong"] = {
        "beta": [2., "fix"], "p": [0.37, "fix"], "Tc": [800., "fix"],
    }
    data = pd.DataFrame({
        "temperature": [0., 799.99, 800., 800.01, 1000., 1000.01],
        "Cp": [0., 30., 30., 30., 40., 40.],
    })
    result = candidate(data, models)
    t = np.array(result.provenance["evaluation"]["temperature"])
    lattice = hc._einstein_Cp(t, theta=300)
    magnetic = hc._xiong_Cp(t, beta=2., p=0.37, Tc=800.)
    expected = lattice.copy()
    expected[t <= 1000] += 0.01*t[t <= 1000]
    expected += magnetic
    expected[t > 1000] = lattice[t > 1000] + magnetic[t > 1000] + hc._melt_Cp(
        t[t > 1000], T_melt=1000, a=46-3*hc.R, b=1e19, c=0,
    )
    np.testing.assert_array_equal(result.predictions, expected)
    assert result.coefficients["xiong"]["p"] == 0.37
    assert result.provenance["xiong_convention"] == "xiong-2012-eq13"
    assert result.optimizer.performed is False


@pytest.mark.parametrize("models", [
    {"debye": {"theta": [300, "fix"]}},
    {"holzapfel": {"theta": [300, "fix"]}},
    {"xiong": {"beta": [2, "fix"], "p": [0.37, "fix"], "Tc": [1043, "fix"]}},
    {"xiong": {"beta": [0.7, "fix"], "p": [0.25, "fix"], "Tn": [67, "fix"]}},
    {"bcm": {
        "beta_1": [0.01, "fix"], "beta_2": [0.001, "fix"],
        "tau": [500, "fix"], "gamma": [30, "fix"], "T_melt": [1000, "fix"],
    }},
    {"linear": {"alpha": [0.01, "fix"], "T_melt": [1000, "fix"]}},
    {"two-state": {
        "expression": "a+b*T", "a": [15000, "fix"], "b": [-5, "fix"],
    }},
    {"offset": {"HM": [100, "fix"], "SM": [10, "fix"], "HM_increment": 2.0}},
])
def test_supported_model_coefficients_and_objectives_match_legacy(models):
    data = pd.DataFrame({"temperature": [300.0, 600.0], "Cp": [20.0, 25.0]})
    original = deepcopy(models)
    raw, fitted = hc.fit_heat_capacity(data, models)
    result = candidate(data, models)
    assert result.objective_value == raw
    assert result.provenance["evaluation"]["recomputed_objective"] == raw
    for name, values in result.coefficients.items():
        for coefficient, value in values.items():
            assert value == fitted[name][coefficient][0]
    assert models == original


def test_unknown_counts_and_reported_objective_are_not_rewritten(data, monkeypatch):
    def minimize(*args, **kwargs):
        return OptimizeResult(
            x=np.array([300.0]), fun=0.125, success=False, message="Stop."
        )

    monkeypatch.setattr(hc, "minimize", minimize)
    result = candidate(data, {"einstein": {"theta": [250, "fit"]}})
    assert result.objective_value == 0.125
    assert result.optimizer.status is None
    assert result.optimizer.iterations is None
    assert result.optimizer.evaluations is None
    assert result.optimizer.model_evaluations == 0
    assert result.provenance["evaluation"]["recomputed_objective"] == 0


def test_returned_named_values_not_optimizer_vector_define_predictions(
    data, monkeypatch
):
    def fit(*args, **kwargs):
        return (
            hc._HeatCapacityOptimizerResult(
                raw_result=object(), objective_value=0.125,
                diagnostics={
                    "performed": True, "success": False, "status": None,
                    "message": "Stop.", "method": "test backend",
                },
                settings={"method": "test backend"},
            ),
            {"einstein": {"theta": [300.0, "fit", 0]}},
        )

    monkeypatch.setattr(hc, "_fit_heat_capacity_result", fit)
    result = candidate(data, {"einstein": {"theta": [250, "fit"]}})
    assert result.coefficients["einstein"]["theta"] == 300.0
    t = np.array(result.provenance["evaluation"]["temperature"])
    np.testing.assert_array_equal(result.predictions, hc._einstein_Cp(t, theta=300))
    assert result.objective_value == 0.125
    assert result.optimizer.method == "test backend"
    assert result.provenance["optimizer_settings"]["method"] == "test backend"
    assert result.provenance["evaluation"]["recomputed_objective"] == 0


def test_repeated_candidate_fits_do_not_change_inputs_or_previous_results(data):
    models = {"einstein": {"theta": [250, "fit"]}}
    first = candidate(data, models)
    snapshot = first.to_dict()
    second = candidate(data, models)
    assert first.to_dict() == snapshot == second.to_dict()
    assert models == {"einstein": {"theta": [250, "fit"]}}


def test_caller_metadata_cannot_override_generated_evidence(data):
    metadata = {"evaluation": "caller note", "normalization_basis": "caller note"}
    result = candidate(data, {"einstein": {"theta": [300, "fix"]}}, provenance=metadata)
    metadata["evaluation"] = "changed"
    assert result.provenance["caller"]["evaluation"] == "caller note"
    assert result.provenance["evaluation"]["scope"] == "legacy_objective_rows"
    assert result.provenance["normalization_basis"] == BASIS


@pytest.mark.parametrize("basis", [None, "", " ", 42])
def test_normalization_must_be_explicit(data, monkeypatch, basis):
    monkeypatch.setattr(
        hc, "_fit_heat_capacity_result", lambda *a, **k: pytest.fail("Called fit")
    )
    with pytest.raises(ValueError, match="normalization_basis"):
        fit_heat_capacity_candidate(data, {}, normalization_basis=basis)


@pytest.mark.parametrize("metadata", [[], {1: "bad key"}, {"value": object()}])
def test_invalid_provenance_is_rejected_before_fitting(data, monkeypatch, metadata):
    monkeypatch.setattr(
        hc, "_fit_heat_capacity_result", lambda *a, **k: pytest.fail("Called fit")
    )
    with pytest.raises(TypeError):
        candidate(data, {"einstein": {"theta": [300, "fix"]}}, provenance=metadata)


def test_cyclic_provenance_is_rejected_before_fitting(data):
    metadata = {}
    metadata["self"] = metadata
    with pytest.raises(ValueError, match="cycles"):
        candidate(data, {"einstein": {"theta": [300, "fix"]}}, provenance=metadata)


def test_nonnumeric_coefficients_are_not_silently_dropped(data):
    with pytest.raises(
        TypeError, match="offset.HM must be a scalar numeric coefficient"
    ):
        candidate(data, {"offset": {"HM": ["a*T", "fix"], "SM": [0, "fix"]}})


def test_backend_exceptions_propagate_without_mutating_inputs(data, monkeypatch):
    models = {"einstein": {"theta": [250, "fit"]}}
    original = deepcopy(data)

    def fail(datasets, model_dict, **kwargs):
        datasets.iloc[0, 0] = -1
        model_dict["einstein"]["theta"][0] = -1
        raise RuntimeError("Backend failure.")

    monkeypatch.setattr(hc, "_fit_heat_capacity_result", fail)
    with pytest.raises(RuntimeError, match="Backend failure"):
        candidate(data, models)
    assert models["einstein"]["theta"][0] == 250
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("backend", ["nelder-mead", "least-squares"])
def test_candidate_fit_never_calls_assessment_writers(
    data, monkeypatch, tmp_path, backend,
):
    from libreCalphad import atomic_io
    from libreCalphad.models import energy

    def forbidden(*args, **kwargs):
        pytest.fail("Candidate fitting must not write or export assessment results.")

    monkeypatch.setattr(atomic_io, "write_json_atomic", forbidden)
    monkeypatch.setattr(atomic_io, "write_xml_atomic", forbidden)
    monkeypatch.setattr(energy, "create_espei_custom_refstate_stable", forbidden)
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "assessment-input.json"
    source.write_text('{"preserve": true}')
    before = source.read_bytes()
    result = candidate(data, {"einstein": {"theta": [250, "fit"]}},
                       optimizer_backend=backend)
    assert result.outcome == "converged"
    assert source.read_bytes() == before
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("backend", ["nelder-mead", "least-squares"])
@pytest.mark.parametrize("fixed", [False, True])
def test_fitting_does_not_import_databases_or_discover_reference_plugins(
    tmp_path, backend, fixed,
):
    models = {"einstein": {"theta": [300, "fix" if fixed else "fit"]}}
    outcome = "not_optimized" if fixed else "converged"
    subprocess.run(
        [sys.executable, "-B", "-c", "\n".join([
            "import sys",
            "sys.path.insert(0, sys.argv[1])",
            "class NoPlugins:",
            "    def find_spec(self, fullname, *args):",
            "        if (fullname.split('.')[0] in ('espei', 'refstate', 'librecalphad_databases')",
            "                or fullname.startswith('libreCalphad.databases')):",
            "            raise AssertionError(f'Unexpected assessment import: {fullname}')",
            "sys.meta_path.insert(0, NoPlugins())",
            "from libreCalphad.fitting import fit_heat_capacity_candidate",
            "data = [{'conditions': {'T': [300., 600.]}, 'values': [20., 25.], "
            "'reference': 'synthetic', 'output': 'CPM'}]",
            "result = fit_heat_capacity_candidate(data, "
            f"{models!r}, "
            f"normalization_basis='J/mol/K', optimizer_backend={backend!r})",
            f"assert result.outcome == {outcome!r}",
            "assert not {'espei', 'refstate'}.intersection(sys.modules)",
        ]), str(Path(__file__).resolve().parents[2])],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )


def test_documented_fit_only_example():
    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs/candidate-fitting.md").read_text()
    section = guide.split("## Fit-only heat-capacity adapter", 1)[1]
    example = section.split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {}
    exec(compile(example, "fit-only-example", "exec"), namespace)
    assert namespace["candidate"].outcome == "not_optimized"
    assert namespace["candidate"].provenance["evaluation"]["synthetic_points"] == 0


@pytest.mark.parametrize("fixed", [False, True])
def test_explicit_backend_matches_default_and_legacy_return(data, fixed):
    models = {"einstein": {"theta": [300, "fix"] if fixed else [250, "fit"]}}
    default = candidate(data, models)
    explicit = candidate(data, models, optimizer_backend="nelder-mead")
    assert explicit.to_dict() == default.to_dict()
    raw, fitted = hc.fit_heat_capacity(data, models, optimizer_backend="nelder-mead")
    assert fitted["einstein"]["theta"][0] == explicit.coefficients["einstein"]["theta"]
    if fixed:
        assert np.isscalar(raw)
        assert raw == explicit.objective_value
    else:
        assert isinstance(raw, OptimizeResult)
        assert raw.fun == explicit.objective_value
    assert explicit.provenance["optimizer_backend"] == "nelder-mead"


@pytest.mark.parametrize("backend", [
    None, "", "Nelder-Mead", "least-squares-lm", "auto", 1, [], {},
])
@pytest.mark.parametrize("entry_point", ["candidate", "legacy"])
def test_unsupported_backend_fails_before_preparing_or_evaluating(
    data, monkeypatch, backend, entry_point,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Unsupported backend must be rejected before numerical work.")

    monkeypatch.setattr(hc, "_prepare_heat_capacity_data", forbidden)
    monkeypatch.setattr(hc, "_evaluate_heat_capacity", forbidden)
    fit = candidate if entry_point == "candidate" else hc.fit_heat_capacity
    with pytest.raises(ValueError, match="optimizer_backend must be 'nelder-mead'"):
        fit(data, {"einstein": {"theta": [300, "fix"]}}, optimizer_backend=backend)


@pytest.mark.parametrize("fixed", [False, True])
def test_measured_model_calls_exclude_named_prediction_review(data, monkeypatch, fixed):
    evaluate = hc._evaluate_heat_capacity
    calls = []

    def counted(x, args):
        calls.append(list(x))
        return evaluate(x, args)

    monkeypatch.setattr(hc, "_evaluate_heat_capacity", counted)
    result = candidate(data, {
        "einstein": {"theta": [300, "fix"] if fixed else [250, "fit"]},
    })
    assert result.optimizer.model_evaluations == result.optimizer.evaluations
    assert result.optimizer.model_evaluations == len(calls) - 1
    assert result.provenance["evaluation"]["model_evaluations"] == 1
    assert calls[-1] == []  # Review uses named fixed coefficients, not optimizer x.
    snapshot = result.to_dict()
    assert snapshot["optimizer"]["model_evaluations"] == len(calls) - 1
    json.dumps(snapshot, allow_nan=False)


def test_runner_matches_direct_legacy_minimization_trace(data, monkeypatch):
    models = {"einstein": {"theta": [250, "fit"]}}
    params, bounds, args = hc._prepare_heat_capacity_fit(data, models)
    direct_trace = []

    def objective(x, args):
        direct_trace.append(x.copy())
        return hc._fit_heat_capacity(x, args)

    direct = hc.minimize(
        objective, x0=params, args=args, bounds=bounds, method="nelder-mead",
        options={"adaptive": False, "maxiter": len(params) * 200},
    )
    original = hc._fit_heat_capacity
    runner_trace = []

    def counted(x, args):
        runner_trace.append(x.copy())
        return original(x, args)

    monkeypatch.setattr(hc, "_fit_heat_capacity", counted)
    result, _ = hc.fit_heat_capacity(data, models)
    np.testing.assert_array_equal(runner_trace, direct_trace)
    np.testing.assert_array_equal(result.x, direct.x)
    assert (result.fun, result.nit, result.nfev, result.status, result.success) == (
        direct.fun, direct.nit, direct.nfev, direct.status, direct.success,
    )
