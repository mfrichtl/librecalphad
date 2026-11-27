"""Optional TRF fits on isolated models; no assessment or acceptance claims."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from libreCalphad.fitting import fit_heat_capacity_candidate, save_candidate
from libreCalphad.models import heat_capacity as hc


def candidate(data, models, **kwargs):
    return fit_heat_capacity_candidate(
        data, models, normalization_basis="supplied test basis",
        optimizer_backend="least-squares", **kwargs,
    )


@pytest.fixture
def linear():
    data = pd.DataFrame({"temperature": [0., 300., 600.], "Cp": [0., 3., 6.]})
    models = {"symbolic": {"expression": "a*T", "a": [0.005, [0., 0.05], "fit"]}}
    return data, models


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("scaled", [False, True])
def test_real_fits_preserve_objective_named_values_and_inputs(
    linear, nonlinear, scaled, tmp_path,
):
    data, models = linear
    expected, model, name, scale = 0.01, "symbolic", "a", 0.01
    if nonlinear:
        data = data.copy()
        data["Cp"] = hc._einstein_Cp(data["temperature"].to_numpy(), theta=300.)
        models = {"einstein": {"theta": [250., "fit"]}}
        expected, model, name, scale = 300., "einstein", "theta", 300.
    before_data, before_models = data.copy(), deepcopy(models)
    result = candidate(data, models, parameter_scales={model: {name: scale}} if scaled
                       else None)
    assert result.outcome == "converged"
    assert result.coefficients[model][name] == pytest.approx(expected, rel=1e-6)
    evaluation = result.provenance["evaluation"]
    assert result.objective_value == evaluation["recomputed_objective"]
    assert result.optimizer.method == "trf"
    assert result.optimizer.iterations is None
    assert result.provenance["optimizer_backend"] == "least-squares"
    assert result.provenance["optimizer_settings"]["options"]["loss"] == "linear"
    evidence = result.provenance["optimizer_evidence"]
    assert len(evidence["reported_residuals"]) == len(data)
    pd.testing.assert_frame_equal(data, before_data)
    assert models == before_models
    json.dumps(result.to_dict(), allow_nan=False)
    from libreCalphad.fitting import load_candidate_snapshot

    assert load_candidate_snapshot(save_candidate(result, tmp_path / "review")) == result.to_dict()


def test_real_bound_activity_is_retained(linear):
    data, models = linear
    models["symbolic"]["a"] = [0.005, [0., 0.008], "fit"]
    result = candidate(data, models, parameter_scales={"symbolic": {"a": 0.01}})
    assert result.outcome == "converged"
    assert result.coefficients["symbolic"]["a"] == pytest.approx(0.008, abs=1e-8)
    assert result.objective_value > 0


def test_measured_calls_include_finite_difference_probes(linear, monkeypatch):
    evaluate, solver = hc._evaluate_heat_capacity, hc.least_squares
    calls, raw = [], []

    def counted(x, args):
        calls.append(list(x))
        return evaluate(x, args)

    def tracked(*args, **kwargs):
        result = solver(*args, **kwargs)
        raw.append(result)
        return result

    monkeypatch.setattr(hc, "_evaluate_heat_capacity", counted)
    monkeypatch.setattr(hc, "least_squares", tracked)
    result = candidate(*linear)
    assert result.optimizer.model_evaluations == len(calls) - 1
    assert result.optimizer.model_evaluations > result.optimizer.evaluations
    assert result.optimizer.evaluations == raw[0].nfev
    evidence = result.provenance["optimizer_evidence"]
    assert evidence["jacobian_evaluations"] == raw[0].njev
    assert result.provenance["evaluation"]["model_evaluations"] == 1


def test_failed_result_normalization_scaling_and_native_return(
    linear, monkeypatch, capsys,
):
    data, models = linear
    raw_results = []

    def solver(fun, *, x0, bounds, args, method, **options):
        np.testing.assert_array_equal(x0, [0.5])
        np.testing.assert_array_equal(bounds, [[0.], [5.]])
        assert method == "trf"
        assert options == {"jac": "2-point", "loss": "linear", "x_scale": 1.,
                           "ftol": 1e-8, "xtol": 1e-8, "gtol": 1e-8, "max_nfev": 100}
        residuals = fun(np.array([0.75]), *args)
        fun(np.array([0.750001]), *args)
        raw = OptimizeResult(
            x=np.array([0.75]), fun=residuals, cost=1234., success=False, status=0,
            message="Maximum function evaluations exceeded.", nfev=100, njev=37,
            jac=np.array([[0.], [1.], [1.]]), grad=np.array([2.]), optimality=3.,
        )
        raw_results.append(raw)
        return raw

    monkeypatch.setattr(hc, "least_squares", solver)
    scales = {"symbolic": {"a": 0.01}}
    result = candidate(data, models, parameter_scales=scales)
    assert result.outcome == "not_converged"
    assert result.optimizer.status == 0
    assert result.optimizer.iterations is None
    assert result.optimizer.evaluations == 100
    assert result.optimizer.model_evaluations == 2
    assert result.coefficients["symbolic"]["a"] == 0.0075
    assert result.objective_value == (
        result.provenance["evaluation"]["recomputed_objective"]
    )
    assert result.objective_value == pytest.approx(np.sqrt(0.125))
    evidence = result.provenance["optimizer_evidence"]
    # Native cost is never replaced by the norm.
    assert evidence["reported_cost"] == 1234.
    assert evidence["reported_optimality"] == 3.
    assert evidence["optimality_basis"] == "solver_coordinates"
    assert evidence["jacobian_evaluations"] == 37
    raw, fitted = hc.fit_heat_capacity(
        data, models, True, optimizer_backend="least-squares", parameter_scales=scales,
    )
    assert raw.fun.shape == (3,)
    np.testing.assert_array_equal(raw.x, [0.0075])
    np.testing.assert_array_equal(raw.jac, [[0.], [100.], [100.]])
    np.testing.assert_array_equal(raw.grad, [200.])
    np.testing.assert_array_equal(raw_results[-1].x, [0.75])
    np.testing.assert_array_equal(raw_results[-1].jac, [[0.], [1.], [1.]])
    assert fitted["symbolic"]["a"][0] == 0.0075
    assert "dimensionless" in capsys.readouterr().out


@pytest.mark.parametrize("location", ["coefficient", "residual", "cost"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_returned_evidence_is_retained(linear, monkeypatch, location, value):
    def solver(*args, **kwargs):
        return OptimizeResult(
            x=np.array([value if location == "coefficient" else 1.]),
            fun=np.array([0., value if location == "residual" else 0., 0.]),
            cost=value if location == "cost" else 0., success=True, message="Reported.",
        )

    monkeypatch.setattr(hc, "least_squares", solver)
    result = candidate(*linear, parameter_scales={"symbolic": {"a": 0.01}})
    assert result.outcome == "invalid"
    assert result.optimizer.success is True
    assert result.optimizer.evaluations is None
    assert result.optimizer.model_evaluations == 0
    if location == "coefficient":
        assert result.predictions == ()
    else:
        assert np.isinf(result.objective_value)
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("initial,bounds", [
    (np.nan, [0., 1.]), (0.5, [0.5, 0.5]), (0.5, [0.6, 1.]),
    (0.5, [1., 0.]), (0.5, [np.nan, 1.]),
])
def test_invalid_initial_or_bounds_fail_before_evaluation(linear, monkeypatch, initial,
                                                         bounds):
    monkeypatch.setattr(
        hc, "least_squares", lambda *a, **k: pytest.fail("solver called"),
    )
    models = {"symbolic": {"expression": "a*T", "a": [initial, bounds, "fit"]}}
    with pytest.raises(ValueError, match="finite initial.*strict"):
        candidate(linear[0], models)


@pytest.mark.parametrize("invalid", ["empty", "nan", "inf"])
def test_unavailable_observations_fail_before_evaluation(linear, monkeypatch, invalid):
    data, models = linear
    if invalid == "empty":
        data = data.iloc[:0]
    else:
        data.loc[1, "Cp"] = np.nan if invalid == "nan" else np.inf
    monkeypatch.setattr(
        hc, "_evaluate_heat_capacity", lambda *a: pytest.fail("evaluated"),
    )
    with pytest.raises(ValueError, match="nonempty finite"):
        candidate(data, models)


@pytest.mark.parametrize("probe", [False, True])
def test_zero_constraints_rejected_at_initial_or_probe_points(linear, probe):
    data, models = linear
    if probe:
        data.loc[1, "Cp"], data.loc[2, "Cp"] = 0., 3.
        models = {"symbolic": {"expression": "a+b*T", "a": [-3., "fit"],
                                "b": [0.01, "fit"]}}
    else:
        data.loc[1, "Cp"] = 0.
    with pytest.raises(ValueError, match="violated exact zero-observation constraint"):
        candidate(data, models)


@pytest.mark.parametrize("probe", [False, True])
def test_nonfinite_predictions_rejected_without_fallback(linear, monkeypatch, probe):
    evaluate = hc._evaluate_heat_capacity
    calls = []

    def failing(x, args):
        calls.append(1)
        if probe and len(calls) == 1:
            return evaluate(x, args)
        return np.full(len(args["Cp_array"]), np.nan)

    monkeypatch.setattr(hc, "_evaluate_heat_capacity", failing)
    monkeypatch.setattr(hc, "minimize", lambda *a, **k: pytest.fail("fallback called"))
    with pytest.raises(ValueError, match="nonfinite Cp/residuals"):
        candidate(*linear)
    assert len(calls) == (2 if probe else 1)


@pytest.mark.parametrize("capacity", [1e-308, 1e-200])
def test_overflowing_residuals_or_norm_fail_explicitly(linear, capacity):
    data, models = linear
    data = data.loc[data["temperature"] > 0].copy()
    data["Cp"] = capacity
    with pytest.raises(ValueError, match="nonfinite model/residual arithmetic"):
        candidate(data, models)


@pytest.mark.parametrize("invalid", [False, True])
def test_all_fixed_evaluation_does_not_invoke_least_squares(
    linear, monkeypatch, invalid,
):
    data, models = linear
    models["symbolic"]["a"] = [0.01, "fix"]
    if invalid:
        data.loc[1, "Cp"] = 0.
    monkeypatch.setattr(
        hc, "least_squares", lambda *a, **k: pytest.fail("solver called"),
    )
    result = candidate(data, models)
    assert result.outcome == ("invalid" if invalid else "not_optimized")
    assert not result.optimizer.performed
    assert result.optimizer.success is None
    assert result.optimizer.model_evaluations == 1
    assert result.provenance["optimizer_settings"] is None
    assert "optimizer_evidence" not in result.provenance


def test_backend_exception_does_not_mutate_caller_inputs(linear, monkeypatch):
    data, models = linear
    before = data.copy(), deepcopy(models)

    def fail(*args, **kwargs):
        raise RuntimeError("Backend stopped.")

    monkeypatch.setattr(hc, "least_squares", fail)
    with pytest.raises(RuntimeError, match="Backend stopped"):
        candidate(data, models)
    pd.testing.assert_frame_equal(data, before[0])
    assert models == before[1]


def test_melt_preparation_and_fixed_magnetic_p_are_unchanged(monkeypatch):
    def solver(fun, *, args, **kwargs):
        x = np.array([11.])
        residuals = fun(x, *args)
        assert residuals.shape == (12,)
        return OptimizeResult(x=x, fun=residuals, cost=np.sum(residuals**2) / 2,
                              success=False, status=0, message="Stopped.")

    monkeypatch.setattr(hc, "least_squares", solver)
    models = {
        "einstein": {"theta": [300., "fix"]},
        "xiong": {"beta": [2., "fix"], "p": [0.37, "fix"], "Tc": [800., "fix"]},
        "melt": {"T_melt": [1000., "fit"], "liquid_Cp": [46., "fix"],
                 "a": [19., "fit"], "b": [0., "fix"], "c": [0., "fix"]},
    }
    data = pd.DataFrame({"temperature": [500., 1050.], "Cp": [30., 40.]})
    result = candidate(data, models, parameter_scales={"melt": {"T_melt": 100.}})
    rows = result.provenance["evaluation"]
    assert result.coefficients["xiong"]["p"] == 0.37
    assert result.coefficients["melt"]["T_melt"] == 1100.
    assert rows["retained_experimental_points"] == 1
    assert rows["synthetic"] == (False,) + (True,) * 11
    assert rows["temperature"][:2] == (500., 1010.)
    assert rows["temperature"][-2:] == (1550., 1550.)
    assert rows["recomputed_objective"] == result.objective_value


def test_documented_least_squares_example_executes():
    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs/candidate-fitting.md").read_text()
    namespace = {}
    for heading in ("## Fit-only heat-capacity adapter",
                    "### Optional least-squares backend"):
        section = guide.split(heading, 1)[1]
        example = section.split("```python\n", 1)[1].split("```", 1)[0]
        exec(compile(example, "least-squares-example", "exec"), namespace)
    assert namespace["ls_candidate"].optimizer.method == "trf"
