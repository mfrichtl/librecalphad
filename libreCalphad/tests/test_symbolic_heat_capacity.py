"""Named Cp bindings against independent formulas, not another shared evaluator."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
import symengine as se
import sympy as sp

from libreCalphad.fitting import fit_heat_capacity_candidate
from libreCalphad.models import heat_capacity as hc


@pytest.fixture(params=["string", "sympy", "symengine"])
def expression_factory(request):
    return {"string": lambda text: text, "sympy": sp.sympify,
            "symengine": se.sympify}[request.param]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("text", ["c+slope*T", "T*slope+c"])
def test_prepared_constant_is_independent_of_key_and_expression_order(
    expression_factory, reverse, text,
):
    coefficients = {"c": [40., "fix"], "slope": [0., "fix"]}
    if reverse:
        coefficients = dict(reversed(list(coefficients.items())))
    models = {"symbolic": {"expression": expression_factory(text), **coefficients,
                           "variable_values": [-999., 123.],
                           "symbols": ["fit"], "unused": [17., "fit"]}}
    before = deepcopy(models)
    data = pd.DataFrame({"temperature": [1200., 1800., 3200.], "Cp": [40.] * 3})
    x, _, args = hc._prepare_heat_capacity_fit(data, models)
    np.testing.assert_array_equal(hc._evaluate_heat_capacity(x, args), [40.] * 3)
    raw, fitted = hc.fit_heat_capacity(data, models)
    assert raw == 0.
    # Compatibility caches include coefficients only, not themselves or metadata.
    assert fitted["symbolic"]["variable_values"] == [
        instruction[0] for instruction in coefficients.values()
    ]
    result = fit_heat_capacity_candidate(data, models, normalization_basis="test basis")
    assert result.outcome == "not_optimized"
    assert result.coefficients == {"symbolic": {"c": 40., "slope": 0.}}
    assert result.predictions == (40.,) * 3
    assert result.provenance["evaluation"]["recomputed_objective"] == 0.
    assert models == before


@pytest.mark.parametrize("scalar", [False, True])
def test_named_scalar_array_evaluation_and_masks(expression_factory, scalar):
    expression = expression_factory("c+slope*T+q*T**2")
    temperatures = np.array([0., 100., 300., 600., 600.001])
    expected = np.where(
        (temperatures > 100.) & (temperatures <= 600.),
        7. + 0.03 * temperatures + 2e-5 * temperatures**2, 0.,
    )
    kwargs = {"expression": expression, "coefficients": {"q": 2e-5, "c": 7.,
                                                          "slope": 0.03},
              "temp_bounds": (100., 600.)}
    if scalar:
        actual = [hc._symbolic_Cp(T_arr=t, **kwargs) for t in temperatures]
    else:
        actual = hc._symbolic_Cp(T_arr=temperatures, **kwargs)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.)


@pytest.mark.parametrize("text,named", [
    ("capacity", {"capacity": 40.}), ("40", {}),
    ("Piecewise((capacity, T > 200), (2*capacity, True))", {"capacity": 40.}),
])
def test_constants_and_piecewise_without_artificial_temperature_coefficient(
    expression_factory, text, named,
):
    expression = expression_factory(text)
    temperatures = np.array([0., 100., 300., 10000., 10001.])
    expected = [0., 80. if "Piecewise" in text else 40., 40., 40., 0.]
    actual = hc._symbolic_Cp(temperatures, expression=expression, coefficients=named)
    np.testing.assert_array_equal(actual, expected)


def test_mask_is_applied_before_singular_expression_evaluation():
    actual = hc._symbolic_Cp(
        [0., 100., 200.], expression="a/T", coefficients={"a": 30.},
    )
    np.testing.assert_array_equal(actual, [0., 0.3, 0.15])


def test_prepared_indices_and_model_local_names_match_independent_formula():
    data = pd.DataFrame({"temperature": [100., 300., 600., 900.], "Cp": [10.] * 4})
    models = {
        "symbolic_low": {"expression": "c+slope*T", "slope": [0.03, "fit"],
                         "c": [7., "fix"], "temp_bounds": [0., 600.]},
        "symbolic_high": {"expression": "c+slope*T", "c": [40., "fit"],
                          "slope": [0.02, "fix"], "temp_bounds": [600., np.inf]},
    }
    initial, _, args = hc._prepare_heat_capacity_fit(data, models)
    trial = np.array(initial)
    trial[args["models"]["symbolic_low"]["slope"][-1]] = 0.05
    trial[args["models"]["symbolic_high"]["c"][-1]] = 50.
    np.testing.assert_array_equal(hc._evaluate_heat_capacity(trial, args),
                                  [12., 22., 37., 68.])


def test_actual_sympy_symbols_preserve_assumptions():
    temperature = sp.Symbol("T", positive=True)
    intercept = sp.Symbol("intercept", real=True)
    expression = intercept + 0.03 * temperature
    actual = hc._symbolic_Cp(
        [100., 300.], expression=expression, coefficients={"intercept": 7.},
    )
    np.testing.assert_allclose(actual, [10., 16.])


@pytest.mark.parametrize("backend", ["nelder-mead", "least-squares"])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_fitted_mixed_coefficients_match_formula_with_either_backend(
    backend, scaled, reverse, expression_factory,
):
    temperatures = np.array([100., 300., 600., 900.])
    observed = 7. + 0.03 * temperatures + 2e-5 * temperatures**2
    data = pd.DataFrame({"temperature": temperatures, "Cp": observed})
    coefficients = {"c": [5., [1., 20.], "fit"],
                    "slope": [0.02, [0., 0.1], "fit"], "q": [2e-5, "fix"]}
    if reverse:
        coefficients = dict(reversed(list(coefficients.items())))
    models = {"symbolic": {
        "expression": expression_factory("c+slope*T+q*T**2"), **coefficients,
        "variable_values": [-999., -999., -999.],
    }}
    scales = {"symbolic": {"c": 10., "slope": 0.03}} if scaled else None
    result = fit_heat_capacity_candidate(
        data, models, normalization_basis="synthetic basis", optimizer_backend=backend,
        parameter_scales=scales,
    )
    assert result.outcome == "converged"
    values = result.coefficients["symbolic"]
    assert values["c"] == pytest.approx(7., abs=0.01)
    assert values["slope"] == pytest.approx(0.03, abs=1e-5)
    expected = (values["c"] + values["slope"] * temperatures
                + values["q"] * temperatures**2)
    np.testing.assert_allclose(result.predictions, expected, rtol=1e-14, atol=0.)
    assert result.objective_value == pytest.approx(
        result.provenance["evaluation"]["recomputed_objective"], abs=1e-14,
    )
    raw, fitted = hc.fit_heat_capacity(
        data, models, optimizer_backend=backend, parameter_scales=scales,
    )
    for name in ("c", "slope"):
        named_value = fitted["symbolic"][name][0]
        assert raw.x[fitted["symbolic"][name][-1]] == named_value
        # Separate solves may differ at roundoff level across symbolic copies.
        assert named_value == pytest.approx(values[name], rel=1e-10, abs=1e-12)
    assert values["q"] == 2e-5


@pytest.mark.parametrize("text,named", [("capacity", {"capacity": [40., "fix"]}),
                                        ("40", {})])
def test_all_fixed_constant_models(expression_factory, text, named):
    model = {"symbolic": {"expression": expression_factory(text), **named}}
    data = pd.DataFrame({"temperature": [0., 300., 20000.], "Cp": [0., 40., 40.]})
    result = fit_heat_capacity_candidate(data, model, normalization_basis="test basis")
    assert result.outcome == "not_optimized"
    # Model default upper bound is infinity.
    assert result.predictions == (0., 40., 40.)
    assert result.objective_value == 0.


@pytest.mark.parametrize("backend", ["nelder-mead", "least-squares"])
def test_original_constant_template_now_fits_its_declared_model(backend):
    data = pd.DataFrame({"temperature": [1200., 1800., 3200.], "Cp": [46.] * 3})
    model = {"symbolic": {"expression": "c+slope*T", "c": [40., [1., 100.], "fit"],
                           "slope": [0., "fix"]}}
    result = fit_heat_capacity_candidate(
        data, model, normalization_basis="synthetic basis", optimizer_backend=backend,
    )
    assert result.outcome == "converged"
    assert result.coefficients["symbolic"]["c"] == pytest.approx(46., abs=1e-4)
    np.testing.assert_array_equal(
        result.predictions, [result.coefficients["symbolic"]["c"]] * 3,
    )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_returned_named_coefficients_keep_failed_candidate_evidence(
    value, monkeypatch,
):
    from scipy.optimize import OptimizeResult

    monkeypatch.setattr(hc, "minimize", lambda *a, **k: OptimizeResult(
        x=np.array([value]), fun=np.inf, success=False, status=2,
        message="Unsuccessful result.", nit=1, nfev=1,
    ))
    model = {"symbolic": {"expression": "c+slope*T", "c": [40., "fit"],
                           "slope": [0., "fix"]}}
    data = pd.DataFrame({"temperature": [300.], "Cp": [40.]})
    result = fit_heat_capacity_candidate(data, model, normalization_basis="test basis")
    assert result.outcome == "invalid"
    assert result.optimizer.success is False
    assert result.predictions == ()
    assert result.provenance["evaluation"]["status"] == (
        "not_evaluated_nonfinite_coefficients"
    )
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("backend", ["nelder-mead", "least-squares"])
@pytest.mark.parametrize("parameters,error,match", [
    ({}, ValueError, "symbolic.c requires a named coefficient"),
    ({"c": []}, ValueError, "requires a value"),
    ({"c": 40.}, ValueError, "requires a value"),
    ({"c": [40., "unknown"]}, ValueError, "exactly one"),
    ({"c": [40., "fit", "fix"]}, ValueError, "exactly one"),
    ({"c": [True, "fix"]}, TypeError, "scalar numeric"),
    ({"c": [[40.], "fix"]}, TypeError, "scalar numeric"),
])
def test_invalid_required_instructions_fail_before_optimizer(
    backend, parameters, error, match, monkeypatch,
):
    monkeypatch.setattr(hc, "minimize", lambda *a, **k: pytest.fail("optimizer called"))
    monkeypatch.setattr(
        hc, "least_squares", lambda *a, **k: pytest.fail("optimizer called"),
    )
    data = pd.DataFrame({"temperature": [300.], "Cp": [40.]})
    with pytest.raises(error, match=match):
        hc.fit_heat_capacity(data, {"symbolic": {"expression": "c", **parameters}},
                             optimizer_backend=backend)


def test_pressure_is_rejected_before_optimizer(expression_factory, monkeypatch):
    monkeypatch.setattr(hc, "minimize", lambda *a, **k: pytest.fail("optimizer called"))
    expression = expression_factory("c+P*T")
    model = {"symbolic": {"expression": expression, "c": [40., "fit"]}}
    data = pd.DataFrame({"temperature": [300.], "Cp": [40.]})
    with pytest.raises(ValueError, match="pressure-dependent"):
        hc.fit_heat_capacity(data, model)
    with pytest.raises(ValueError, match="pressure-dependent"):
        hc._symbolic_Cp(300., expression=expression, coefficients={"c": 40.})


def test_ambiguous_symbol_names_are_rejected():
    a, other_a = sp.Symbol("a"), sp.Symbol("a", positive=True)
    with pytest.raises(ValueError, match="unique symbols"):
        hc._symbolic_Cp(300., expression=a+other_a, coefficients={"a": 40.})


def test_legacy_positional_signature_remains_available():
    temperature, coefficient = se.symbols("T a")
    values = [0.25]
    before = list(values)
    actual = hc._symbolic_Cp(
        [0., 300., 600.], values, coefficient*temperature, (0, np.inf),
    )
    np.testing.assert_array_equal(actual, [0., 75., 150.])
    assert values == before


def test_multi_coefficient_positional_vector_keeps_expression_order():
    expression = se.sympify("c+slope*T")
    named = {"c": 7., "slope": 0.03}
    # Legacy callers must supply values in this expression's own symbol order.
    values = [named[str(symbol)] for symbol in expression.free_symbols
              if str(symbol) != "T"]
    actual = hc._symbolic_Cp([300., 600.], values, expression, (0, np.inf))
    np.testing.assert_allclose(actual, [16., 25.], rtol=1e-14, atol=0.)


def test_conflicting_or_missing_low_level_bindings_fail_explicitly():
    with pytest.raises(ValueError, match="not both"):
        hc._symbolic_Cp(300., [40.], "c", coefficients={"c": 40.})
    with pytest.raises(ValueError, match="Missing symbolic Cp coefficients"):
        hc._symbolic_Cp(300., expression="c", coefficients={})
    with pytest.raises(ValueError, match="coefficient count"):
        hc._symbolic_Cp(300., [], "c")
