"""Isolated residual/coordinate helpers, with no assessment or phase assumptions."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from libreCalphad.fitting import fit_heat_capacity_candidate
from libreCalphad.models import heat_capacity as hc
from libreCalphad.models._heat_capacity_numerics import (
    _prepare_parameter_scaling, _relative_residuals,
)


def test_residuals_are_aligned_and_preserve_legacy_nonzero_norm():
    observed = np.array([0., 10., -30., 0., 1e-20, 20.])
    predicted = np.array([0., 11., -27., 0., 1.2e-20, 18.])
    rows = _relative_residuals(predicted, observed)
    nonzero = observed != 0
    expected = (predicted[nonzero] - observed[nonzero]) / observed[nonzero]
    np.testing.assert_array_equal(rows.values[nonzero], expected)
    np.testing.assert_array_equal(rows.values[~nonzero], [0., 0.])
    assert rows.norm() == np.sqrt(np.sum(np.square(expected)))
    assert rows.norm() == hc._calc_RSE(predicted, observed, [])
    assert not rows.zero_constraint_violations.any()
    assert not rows.nonfinite_inputs.any()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int16])
def test_residual_norm_preserves_arithmetic_dtype(dtype):
    observed = np.array([0., 10., 20., 30.], dtype=dtype)
    predicted = np.array([0., 11., 18., 31.], dtype=dtype)
    nonzero = observed != 0
    residuals = (predicted[nonzero] - observed[nonzero]) / observed[nonzero]
    rows = _relative_residuals(predicted, observed)
    assert rows.values.dtype == residuals.dtype
    assert rows.norm() == np.sqrt(np.sum(np.square(residuals)))


@pytest.mark.parametrize("value", [1., -1., 1e-200])
def test_zero_observation_violations_are_not_finite_penalties(value):
    rows = _relative_residuals([0., value, 11.], [0., 0., 10.])
    np.testing.assert_array_equal(rows.zero_constraint_violations, [False, True, False])
    assert rows.values[0] == 0
    assert np.isnan(rows.values[1])
    assert rows.values[2] == 0.1
    assert rows.norm() == np.inf


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("location", ["predicted", "observed"])
def test_nonfinite_residual_rows_remain_unavailable(value, location):
    predicted, observed = [0., 11., 20.], [0., 10., 20.]
    (predicted if location == "predicted" else observed)[2] = value
    rows = _relative_residuals(predicted, observed)
    np.testing.assert_array_equal(rows.nonfinite_inputs, [False, False, True])
    assert np.isnan(rows.values[2])
    assert rows.norm() == np.inf


def test_residuals_require_aligned_shapes():
    with pytest.raises(ValueError, match="identical shapes"):
        _relative_residuals([1., 2.], [[1., 2.]])


@pytest.fixture
def prepared():
    # Deliberately opposite declaration/optimizer order, spanning extreme scales.
    data = pd.DataFrame({"temperature": [0., 10., 20.], "Cp": [0., 2., 4.]})
    models = {
        "symbolic": {"expression": "a*T+b*T**2+c*T**3",
                     "a": [0.1, "fit"], "b": [1e-13, "fit"], "c": [1e40, "fit"]},
    }
    return hc._prepare_heat_capacity_fit(data, models)


def test_named_scaling_preserves_predictions_residuals_bounds_and_inputs(prepared):
    params, bounds, args = prepared
    scales = {"symbolic": {"c": 1e40, "b": 1e-13, "a": 0.1}}
    before = deepcopy(scales)
    scaling = _prepare_parameter_scaling(params, bounds, args["models"], scales)
    restored = scaling.to_physical(scaling.initial)
    np.testing.assert_array_equal(restored, params)
    np.testing.assert_array_equal(
        hc._evaluate_heat_capacity(restored, args),
        hc._evaluate_heat_capacity(params, args),
    )
    np.testing.assert_array_equal(
        hc._heat_capacity_residuals(restored, args).values,
        hc._heat_capacity_residuals(params, args).values,
    )
    assert hc._heat_capacity_residuals(restored, args).norm() == hc._fit_heat_capacity(
        params, args,
    )
    assert scaling.bounds == bounds  # All endpoints remain signed infinities.
    assert scales == before


def candidate(data, models, **kwargs):
    return fit_heat_capacity_candidate(
        data, models, normalization_basis="supplied test basis", **kwargs,
    )


@pytest.fixture
def einstein_data():
    t = np.array([0., 100., 300., 600.])
    return pd.DataFrame({"temperature": t, "Cp": hc._einstein_Cp(t, theta=300.)})


@pytest.mark.parametrize("scales,error", [
    ([], TypeError), ({"einstein": []}, TypeError), ({1: {"theta": 300}}, TypeError),
    ({"einstein": {1: 300}}, TypeError), ({"einstein": {}}, ValueError),
    ({}, ValueError), ({"einstein": {"theta": 300, "unknown": 1}}, ValueError),
    ({"other": {"theta": 300}}, ValueError),
])
def test_scaling_rejects_incomplete_or_unrecognized_names_before_evaluation(
    einstein_data, monkeypatch, scales, error,
):
    monkeypatch.setattr(
        hc, "_evaluate_heat_capacity", lambda *a: pytest.fail("evaluated"),
    )
    with pytest.raises(error, match="parameter_scales"):
        candidate(einstein_data, {"einstein": {"theta": [250., "fit"]}},
                  parameter_scales=scales)


@pytest.mark.parametrize("scale", [
    0., -1., True, np.bool_(True), np.nan, np.inf, -np.inf, "300", [300], 10**1000,
])
def test_scales_must_be_representable_positive_finite_numbers(einstein_data, scale):
    with pytest.raises(ValueError, match="finite and positive"):
        candidate(einstein_data, {"einstein": {"theta": [250., "fit"]}},
                  parameter_scales={"einstein": {"theta": scale}})


@pytest.mark.parametrize("initial,bounds,scale", [
    (1e300, (-np.inf, np.inf), 1e-300),
    (1e-300, (-np.inf, np.inf), 1e300),
    (1., (-1e300, 1e300), 1e-300),
    (0., (1e-300, 1.), 1e300),
])
def test_unrepresentable_coordinate_transforms_are_rejected(initial, bounds, scale):
    with pytest.raises(ValueError, match="cannot be represented"):
        _prepare_parameter_scaling(
            [initial], (bounds,), {"symbolic": {"a": [initial, "fit", 0]}},
            {"symbolic": {"a": scale}},
        )


def test_scaled_runner_maps_initial_bounds_results_and_simplex(
    einstein_data, monkeypatch,
):
    raw_results = []

    def minimize(fun, *, x0, args, bounds, method, options):
        np.testing.assert_array_equal(x0, [2.5])
        assert bounds == ((0., 25.),)
        assert method == "nelder-mead"
        assert options == {"adaptive": False, "maxiter": 200}
        x = np.array([3.])
        result = OptimizeResult(
            x=x, fun=fun(x, args), success=False, status=2, message="Stop.",
            nit=200, nfev=40,
            final_simplex=(np.array([[3.], [3.1]]), np.array([0., 1.])),
        )
        raw_results.append(result)
        return result

    monkeypatch.setattr(hc, "minimize", minimize)
    models = {"einstein": {"theta": [250., "fit"]}}
    scales = {"einstein": {"theta": 100.}}
    result = candidate(einstein_data, models, parameter_scales=scales)
    assert result.coefficients["einstein"]["theta"] == 300.
    assert result.objective_value == (
        result.provenance["evaluation"]["recomputed_objective"]
    )
    assert result.outcome == "not_converged"
    assert result.optimizer.evaluations == 40
    assert result.optimizer.model_evaluations == 1
    evidence = result.provenance["parameter_scaling"]["parameters"]["einstein"]["theta"]
    assert evidence == {"scale": 100., "physical_initial": 250.,
                        "physical_bounds": (0., 2500.), "optimizer_initial": 2.5,
                        "optimizer_bounds": (0., 25.), "optimizer_final": 3.}
    raw, fitted = hc.fit_heat_capacity(einstein_data, models, parameter_scales=scales)
    np.testing.assert_array_equal(raw.x, [300.])
    np.testing.assert_allclose(raw.final_simplex[0], [[300.], [310.]])
    np.testing.assert_array_equal(raw.final_simplex[1], [0., 1.])
    assert fitted["einstein"]["theta"][0] == 300.
    np.testing.assert_array_equal(raw_results[-1].x, [3.])
    assert models == {"einstein": {"theta": [250., "fit"]}}
    assert scales == {"einstein": {"theta": 100.}}


def test_actual_scaled_fit_returns_physical_named_predictions(einstein_data, tmp_path):
    from libreCalphad.fitting import save_candidate
    from libreCalphad.fitting import load_candidate_snapshot

    models = {"einstein": {"theta": [250., "fit"]}}
    default = candidate(einstein_data, models)
    explicit_none = candidate(einstein_data, models, parameter_scales=None)
    assert default.to_dict() == explicit_none.to_dict()
    scaled = candidate(
        einstein_data, models, parameter_scales={"einstein": {"theta": 300.}},
    )
    assert scaled.outcome == "converged"
    assert scaled.coefficients["einstein"]["theta"] == pytest.approx(300., abs=0.01)
    assert scaled.objective_value == (
        scaled.provenance["evaluation"]["recomputed_objective"]
    )
    np.testing.assert_allclose(scaled.predictions, einstein_data["Cp"], rtol=1e-5)
    bundle = save_candidate(scaled, tmp_path / "scaled-review")
    assert load_candidate_snapshot(bundle) == scaled.to_dict()


def test_fixed_and_implicitly_fixed_coefficients_do_not_accept_scales(einstein_data):
    with pytest.raises(ValueError, match="unexpected=.*einstein.theta"):
        candidate(einstein_data, {"einstein": {"theta": [300., "fix"]}},
                  parameter_scales={"einstein": {"theta": 300.}})
    models = {"melt": {"T_melt": [300., "fix"], "liquid_Cp": [46., "fix"],
                       "a": [10., "fit"], "b": [0., "fix"], "c": [0., "fix"]}}
    with pytest.raises(ValueError, match="unexpected=.*melt.a"):
        candidate(einstein_data, models, parameter_scales={"melt": {"a": 10.}})
    fixed = candidate(einstein_data, {"einstein": {"theta": [300., "fix"]}},
                      parameter_scales={})
    assert fixed.outcome == "not_optimized"
    assert fixed.optimizer.model_evaluations == 1
    assert fixed.provenance["parameter_scaling"]["parameters"] == {}


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_scaled_failed_fit_numbers_and_infinite_bounds_remain_evidence(
    monkeypatch, value,
):
    def minimize(*args, **kwargs):
        return OptimizeResult(
            x=np.array([value]), fun=value, success=False, message="Failed.",
        )

    monkeypatch.setattr(hc, "minimize", minimize)
    data = pd.DataFrame({"temperature": [300., 600.], "Cp": [3., 6.]})
    result = candidate(data, {"symbolic": {"expression": "a*T", "a": [0.01, "fit"]}},
                       parameter_scales={"symbolic": {"a": 0.01}})
    assert result.outcome == "invalid"
    assert not result.optimizer.success
    assert result.optimizer.model_evaluations == 0
    assert result.predictions == ()
    snapshot = result.to_dict()
    evidence = snapshot["provenance"]["parameter_scaling"]["parameters"]
    evidence = evidence["symbolic"]["a"]
    assert evidence["physical_bounds"] == evidence["optimizer_bounds"] == [
        {"kind": "nonfinite", "value": "-Infinity"},
        {"kind": "nonfinite", "value": "Infinity"},
    ]
    assert isinstance(evidence["optimizer_final"], dict)
    json.dumps(snapshot, allow_nan=False)


def test_scaled_melt_uses_original_rows_and_boundary_masks(monkeypatch):
    def minimize(fun, *, args, **kwargs):
        x = np.array([11.])
        rows = hc._heat_capacity_residuals([1100.], args)
        assert len(rows.values) == 12
        value = fun(x, args)
        assert rows.norm() == value
        return OptimizeResult(x=x, fun=value, success=False, message="Stop.")

    monkeypatch.setattr(hc, "minimize", minimize)
    models = {
        "einstein": {"theta": [300., "fix"]},
        "melt": {"T_melt": [1000., "fit"], "liquid_Cp": [46., "fix"],
                 "a": [19., "fit"], "b": [0., "fix"], "c": [0., "fix"]},
    }
    data = pd.DataFrame({"temperature": [500., 1050.], "Cp": [30., 40.]})
    result = candidate(data, models, parameter_scales={"melt": {"T_melt": 100.}})
    rows = result.provenance["evaluation"]
    assert result.coefficients["melt"]["T_melt"] == 1100.
    assert rows["retained_experimental_points"] == 1
    assert rows["synthetic_points"] == 11
    assert rows["temperature"][:2] == (500., 1010.)
    assert rows["temperature"][-2:] == (1550., 1550.)
    assert rows["synthetic"] == (False,) + (True,) * 11
    assert rows["recomputed_objective"] == result.objective_value
    np.testing.assert_array_equal(
        result.predictions[:6], hc._einstein_Cp(rows["temperature"][:6], theta=300.),
    )


def test_documented_scaling_example_executes():
    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs/candidate-fitting.md").read_text()
    namespace = {}
    for heading in ("## Fit-only heat-capacity adapter",
                    "### Explicit parameter scaling"):
        section = guide.split(heading, 1)[1]
        example = section.split("```python\n", 1)[1].split("```", 1)[0]
        exec(compile(example, "scaling-example", "exec"), namespace)
    assert namespace["scaled_candidate"].provenance["parameter_scaling"]["parameters"]
