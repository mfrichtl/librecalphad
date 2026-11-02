"""Two-state bindings checked against independent thermodynamic formulas."""

from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycalphad import Database, variables as v
import pytest
import symengine as se
import sympy as sp

from libreCalphad import plotting
from libreCalphad.databases.db_utils import upsert_db_param_from_models
from libreCalphad.fitting import fit_heat_capacity_candidate
from libreCalphad.models import energy as en
from libreCalphad.models import heat_capacity as hc


@pytest.fixture(params=[str, sp.sympify, se.sympify])
def expression_factory(request):
    return request.param


def properties(temperatures, a=15000., b=-5., c=-1., q=0.):
    """Independent closed forms for gap=a+b*T+c*T*log(T)+q*T**2."""
    temperatures = np.asarray(temperatures, dtype=float)
    gap = a + b*temperatures + c*temperatures*np.log(temperatures) + q*temperatures**2
    fraction = np.exp(-np.logaddexp(0., gap/(hc.R*temperatures)))
    delta_h = a - c*temperatures - q*temperatures**2
    gibbs = -hc.R*temperatures*np.logaddexp(0., -gap/(hc.R*temperatures))
    return {
        "G": gibbs, "H": fraction*delta_h,
        "S": (fraction*delta_h - gibbs)/temperatures,
        "Cp": (fraction*(-c-2*q*temperatures)
               + fraction*(1-fraction)*delta_h**2/(hc.R*temperatures**2)),
    }


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("text", ["a+b*T+c*T*log(T)+q*T**2",
                                  "q*T**2+T*log(T)*c+T*b+a"])
def test_named_bindings_match_independent_g_h_s_cp(
    expression_factory, reverse, legacy, text,
):
    expression = expression_factory(text)
    named = {"a": 15000., "b": -5., "c": -1., "q": 0.001}
    if reverse:
        named = dict(reversed(list(named.items())))
    binding = ({name: [value] for name, value in named.items()} if legacy
               else {"coefficients": named})
    before = deepcopy(binding)
    temperatures = np.array([300., 800., 1500.])
    expected = properties(temperatures, **named)
    # A stale symbols cache must neither omit a coefficient nor introduce one.
    kwargs = {"expression": expression, "symbols": ["WRONG", "fit"],
              "variable_values": [-999., 100.], "unused": [99., "fit"], **binding}
    actual = hc._twostate_Cp(temperatures, **kwargs)
    np.testing.assert_allclose(actual, expected["Cp"], rtol=1e-12)
    gibbs = en._twostate_gibbs(None, ret_expr=True, **kwargs)
    temperature = se.Symbol("T")
    expressions = {"G": gibbs, "H": gibbs-temperature*gibbs.diff(temperature),
                   "S": -gibbs.diff(temperature),
                   "Cp": -temperature*gibbs.diff(temperature, 2)}
    for name, expr in expressions.items():
        values = [float(expr.subs({temperature: t})) for t in temperatures]
        np.testing.assert_allclose(values, expected[name], rtol=1e-12)
    assert binding == before


@pytest.mark.parametrize("text,named", [("gap", {"gap": 15000.}), ("15000", {}),
                                        ("0", {})])
def test_constant_gaps_and_scalar_array_dispatch(expression_factory, text, named):
    expression = expression_factory(text)
    gap = 0. if text == "0" else 15000.
    for temperatures in (np.float32(300.), [], [[300., 1000.]]):
        actual = hc._twostate_Cp(
            temperatures, expression=expression, coefficients=named,
        )
        assert np.shape(actual) == np.shape(temperatures)
        expected = properties(temperatures, a=gap, b=0., c=0.)["Cp"]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.)


def test_bind_actual_assumed_symbols_before_canonicalizing_temperature():
    temperature = sp.Symbol("T", positive=True)
    a, b = sp.Symbol("a", real=True), sp.Symbol("b", positive=True)
    kwargs = {"expression": a + b*temperature, "coefficients": {"a": 15000., "b": 5.}}
    expected = properties([300., 1000.], b=5., c=0.)
    np.testing.assert_allclose(hc._twostate_Cp([300., 1000.], **kwargs), expected["Cp"])
    np.testing.assert_allclose(
        en._twostate_gibbs([300., 1000.], **kwargs), expected["G"],
    )


@pytest.mark.parametrize("text,named", [("gap", {"gap": [15000., "fix"]}),
                                        ("15000", {})])
def test_constant_all_fixed_candidate(expression_factory, text, named):
    temperatures = [300., 1000.]
    expected = properties(temperatures, b=0., c=0.)["Cp"]
    data = pd.DataFrame({"temperature": temperatures, "Cp": expected})
    result = fit_heat_capacity_candidate(
        data, {"two-state": {"expression": expression_factory(text), **named}},
        normalization_basis="explicit synthetic molar basis",
    )
    assert result.outcome == "not_optimized"
    np.testing.assert_allclose(result.predictions, expected, rtol=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("backend", ["nelder-mead", "least-squares"])
@pytest.mark.parametrize("scaled", [False, True])
def test_fit_and_candidate_predictions_use_returned_named_values(
    expression_factory, reverse, backend, scaled,
):
    temperatures = np.array([300., 600., 1000., 1500.])
    data = pd.DataFrame({
        "temperature": temperatures, "Cp": properties(temperatures)["Cp"],
    })
    instructions = {"a": [14000., [10000., 20000.], "fit"],
                    "b": [-5., "fix"], "c": [-1., "fix"]}
    if reverse:
        instructions = dict(reversed(list(instructions.items())))
    models = {"two-state": {
        "expression": expression_factory("a+b*T+c*T*log(T)"), **instructions,
        "symbols": ["WRONG"], "variable_values": [-999.], "unused": [42., "fit"],
    }}
    before = deepcopy(models)
    scales = {"two-state": {"a": 15000.}} if scaled else None
    result = fit_heat_capacity_candidate(
        data, models, normalization_basis="explicit synthetic molar basis",
        optimizer_backend=backend, parameter_scales=scales,
    )
    assert result.outcome == "converged"
    named = dict(result.coefficients["two-state"])
    # Scaled NM retains its coordinate stopping tolerance, not physical-unit xtol.
    assert named["a"] == pytest.approx(15000., abs=1.)
    np.testing.assert_allclose(
        result.predictions, properties(temperatures, **named)["Cp"], rtol=1e-12,
    )
    assert result.objective_value == pytest.approx(
        result.provenance["evaluation"]["recomputed_objective"], abs=1e-14,
    )
    assert models == before


def test_prepared_indices_bounds_and_metadata_do_not_assign_coefficient_values():
    temperatures = np.array([300., 600., 1000.])
    models = {"two-state": {"expression": "a+b*T+c*T*log(T)",
                             "a": [14000., [10000., 20000.], "fit"],
                             "b": [-4., [-10., 0.], "fit"], "c": [-1., "fix"],
                             "unused": [99., "fit"]}}
    data = pd.DataFrame({"temperature": temperatures, "Cp": [1., 2., 3.]})
    initial, bounds, args = hc._prepare_heat_capacity_fit(data, models)
    prepared = args["models"]["two-state"]
    trial = np.array(initial)
    for name, value, window in (
        ("a", 15000., (10000., 20000.)), ("b", -5., (-10., 0.)),
    ):
        index = prepared[name][-1]
        trial[index] = value
        assert tuple(bounds[index]) == window
    prepared["symbols"] = ["unused"]
    prepared["variable_values"] = [-999., -999.]
    np.testing.assert_allclose(hc._evaluate_heat_capacity(trial, args),
                               properties(temperatures)["Cp"], rtol=1e-12)


@pytest.mark.parametrize("fit_first", [False, True])
def test_plot_ignores_missing_or_stale_caches(expression_factory, fit_first):
    models = {"two-state": {"expression": expression_factory("a+b*T+c*T*log(T)"),
                             "a": [15000., "fix"], "b": [-5., "fix"],
                             "c": [-1., "fix"], "unused": [99., "fit"]}}
    temperatures = np.array([300., 1000., 1500.])
    datasets = [{"output": "CPM", "conditions": {"T": temperatures.tolist()},
                 "values": properties(temperatures)["Cp"].tolist(),
                 "reference": "synthetic two-state"}]
    if fit_first:
        raw, models = hc.fit_heat_capacity(datasets, models, verbose=True)
        assert raw == pytest.approx(0., abs=1e-14)
        models["two-state"].update(symbols=["WRONG"], variable_values=[-999.])
    before = deepcopy(models)
    fig, ax = plotting.plot_heat_capacity_from_models(models, datasets)
    try:
        curves = [line for line in ax.lines if len(line.get_xdata()) == 1000]
        assert len(curves) == 2
        for line in curves:
            temperatures = np.asarray(line.get_xdata())
            expected = np.zeros_like(temperatures)
            expected[1:] = properties(temperatures[1:])["Cp"]
            np.testing.assert_allclose(
                line.get_ydata(), expected, rtol=1e-12, atol=1e-14,
            )
    finally:
        plt.close(fig)
    assert models == before


@pytest.mark.parametrize("constituents,ratios", [((("AL",),), (1,)),
                                                 ((("AL",), ("NI",)), (1, 1))])
def test_native_gap_transfer_before_after_xml(expression_factory, constituents, ratios,
                                             tmp_path):
    db = Database()
    components = [array[0] for array in constituents]
    db.elements.update(components)
    db.species.update(v.Species(name) for name in components)
    db.add_phase("SYNTH", {}, ratios)
    db.add_phase_constituents("SYNTH", constituents)
    ordered = tuple(tuple(v.Species(name) for name in array) for array in constituents)
    models = {"two-state": {"expression": expression_factory("a+b*T+c*T*log(T)"),
                             "a": [15000.], "b": [-5.], "c": [-1.],
                             "symbols": ["WRONG"], "variable_values": [99.]}}
    before = deepcopy(models)
    upsert_db_param_from_models(db, models, "SYNTH", ordered)
    upsert_db_param_from_models(db, models, "SYNTH", ordered)
    path = tmp_path / "native.xml"
    db.to_file(path)
    for database in (db, Database(path)):
        records = database._parameters.all()
        assert len(records) == 1
        record = records[0]
        assert record["parameter_type"] == "GD"
        assert record["constituent_array"] == ordered
        for temp in (300., 1000., 9999.999):
            gap = float(record["parameter"].subs({v.T: temp}))
            assert gap == pytest.approx(15000.-5.*temp-temp*np.log(temp), rel=1e-12)
        assert float(record["parameter"].subs({v.T: 10000.})) == 0.
    assert models == before


@pytest.mark.parametrize("helper", [hc._twostate_Cp, en._twostate_gibbs])
@pytest.mark.parametrize("value,error,match", [
    (True, TypeError, "scalar numeric"), ([15000.], TypeError, "scalar numeric"),
    ("15000", TypeError, "scalar numeric"), (np.nan, ValueError, "finite"),
    (np.inf, ValueError, "finite"), (-np.inf, ValueError, "finite"),
])
def test_invalid_named_coefficients_fail_explicitly(helper, value, error, match):
    with pytest.raises(error, match=match):
        helper(300., expression="a", coefficients={"a": value})


@pytest.mark.parametrize("helper", [hc._twostate_Cp, en._twostate_gibbs])
@pytest.mark.parametrize("values", [None, 15000., [], np.array(15000.),
                                     np.array([[15000.]])])
def test_invalid_legacy_sequences_fail_explicitly(helper, values):
    with pytest.raises(ValueError, match="must be a nonempty sequence"):
        helper(300., expression="a", a=values)


@pytest.mark.parametrize("helper", [hc._twostate_Cp, en._twostate_gibbs])
def test_missing_conflicting_pressure_and_ambiguous_inputs_are_rejected(helper):
    with pytest.raises(ValueError, match="Missing two-state coefficient 'a'"):
        helper(300., expression="a", coefficients={})
    with pytest.raises(TypeError, match="named mapping"):
        helper(300., expression="a", coefficients=[15000.])
    with pytest.raises(ValueError, match="not both"):
        helper(300., expression="a", coefficients={"a": 15000.}, a=[15000.])
    with pytest.raises(ValueError, match="pressure dependence"):
        helper(300., expression="a+P*T", coefficients={"a": 15000.})
    expression = sp.Symbol("a") + sp.Symbol("a", positive=True)
    with pytest.raises(ValueError, match="unique symbols"):
        helper(300., expression=expression, coefficients={"a": 15000.})


@pytest.mark.parametrize("instruction,match", [
    ([], "value and 'fit'"), ([15000.], "value and 'fit'"),
    ([15000., "fit", "fix"], "exactly one"),
    ([np.inf, "fix"], "finite"), ([True, "fix"], "scalar numeric"),
])
def test_invalid_fit_instructions_fail_before_optimization(instruction, match):
    data = pd.DataFrame({"temperature": [300.], "Cp": [1.]})
    with pytest.raises((ValueError, TypeError), match=match):
        hc.fit_heat_capacity(data, {"two-state": {"expression": "a", "a": instruction}})


@pytest.mark.parametrize("definition,match", [
    ({"expression": "a"}, "requires a named coefficient"),
    ({"expression": "a+P*T", "a": [15000., "fix"]}, "pressure dependence"),
])
def test_invalid_models_are_rejected_without_calling_optimizer(definition, match,
                                                             monkeypatch):
    monkeypatch.setattr(
        hc, "minimize", lambda *args, **kwargs: pytest.fail("optimizer"),
    )
    data = pd.DataFrame({"temperature": [300.], "Cp": [1.]})
    with pytest.raises(ValueError, match=match):
        hc.fit_heat_capacity(data, {"two-state": definition})


@pytest.mark.parametrize("values,match", [({}, "Missing two-state parameter"),
                                        ({"a": [np.inf]}, "finite"),
                                        ({"a": []}, "nonempty sequence")])
def test_invalid_native_gap_does_not_insert_a_record(values, match):
    db = Database()
    with pytest.raises(ValueError, match=match):
        upsert_db_param_from_models(
            db, {"two-state": {"expression": "a", **values}}, "SYNTH", (("AL",),),
        )
    assert db._parameters.all() == []


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_returned_values_retain_failed_candidate(value, monkeypatch):
    from scipy.optimize import OptimizeResult

    monkeypatch.setattr(hc, "minimize", lambda *args, **kwargs: OptimizeResult(
        x=np.array([value]), fun=np.inf, success=False, status=2,
        message="Failed fit.", nit=1, nfev=1,
    ))
    data = pd.DataFrame({"temperature": [300.], "Cp": [1.]})
    result = fit_heat_capacity_candidate(
        data, {"two-state": {"expression": "a", "a": [15000., "fit"]}},
        normalization_basis="synthetic molar basis",
    )
    assert result.outcome == "invalid"
    assert result.predictions == ()
    assert result.optimizer.message == "Failed fit."


def test_documented_two_state_example_executes():
    repository = Path(__file__).resolve().parents[2]
    guide = (repository / "docs/candidate-fitting.md").read_text()
    section = guide.split("### Two-state Gibbs-difference binding", 1)[1]
    example = section.split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {}
    exec(compile(example, "two-state-example", "exec"), namespace)
    np.testing.assert_allclose(
        namespace["two_state_cp"], properties([300., 1000.])["Cp"], rtol=1e-12,
    )
