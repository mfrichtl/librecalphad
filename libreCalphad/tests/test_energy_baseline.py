"""Fixed energy preparation and isolated two-state thermodynamic evidence."""

from copy import deepcopy
from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import symengine as se
import sympy as sp

from libreCalphad.fitting import (
    CandidateFit, FitObjective, OptimizerDiagnostics, evaluate_twostate_baseline,
    fit_heat_capacity_candidate, prepare_fixed_energy_models,
)
from libreCalphad.fitting.heat_capacity import _model_snapshot
from libreCalphad.fitting.unary_trial import _export_models
from libreCalphad.models import heat_capacity as hc


BASIS = "supplied synthetic molar basis; no conversion"


def candidate(models, coefficients):
    return CandidateFit(
        coefficients=coefficients,
        objective=FitObjective("synthetic", "supplied numerical fixture", "1"),
        objective_value=0., predictions=[1.],
        optimizer=OptimizerDiagnostics(True, True, 0, "synthetic", "synthetic"),
        provenance={"model_configuration": _model_snapshot(models),
                    "normalization_basis": BASIS},
    )


@pytest.fixture
def inputs():
    models = {
        "einstein": {"theta": [300., "fit"]},
        "xiong": {"beta": [0.7, "fix"], "p": [0.25, "fix"], "Tn": [67., "fix"]},
        "symbolic": {"expression": "a*T+b*T**4", "a": [0.01, "fit"],
                     "b": [1e-13, "fix"], "temp_bounds": [0., float("inf")]},
        "two-state": {"expression": "a+b*T", "a": [10000., [1., 20000.], "fit", 7],
                      "b": [-3., "fix"], "symbols": ["WRONG"],
                      "variable_values": [-99., -99.], "unused": [99., "fit"]},
        "melt": {"T_melt": [1811., "fix"], "liquid_Cp": [46., "fix"],
                 "a": [21., "fix"], "b": [3e20, "fit"], "c": [-2e40, "fit"],
                 "solid_enthalpy": [-16500.], "solid_entropy": [-113.]},
        "offset": {"HM": [180., "fix"], "SM": [-187., "fix"],
                   "HM_increment": 9., "SM_increment": 0.01},
    }
    coefficients = {
        name: {key: values[0] for key, values in definition.items()
               if isinstance(values, list) and key not in (
                   "symbols", "variable_values", "temp_bounds", "unused",
               )}
        for name, definition in models.items()
    }
    coefficients["einstein"]["theta"] = 350.
    coefficients["two-state"] = {"b": -3.2, "a": 11000.}
    return models, candidate(models, coefficients)


@pytest.mark.parametrize("reset", [False, True])
def test_preparation_preserves_named_cp_and_records_only_requested_resets(inputs, reset):
    models, selected = inputs
    before, snapshot = deepcopy(models), selected.to_dict()
    result = prepare_fixed_energy_models(selected, models, reset_offsets=reset)
    fixed = result["models"]
    reset_names = {(r["model"], r["name"]) for r in result["offset_resets"]}
    expected = {("offset", n) for n in ("HM", "SM", "HM_increment", "SM_increment")}
    expected |= {("melt", n) for n in ("solid_enthalpy", "solid_entropy")}
    assert reset_names == (expected if reset else set())
    for model, coefficients in selected.coefficients.items():
        for name, value in coefficients.items():
            assert fixed[model][name] == [0. if (model, name) in reset_names else value, "fix"]
    for name in ("HM_increment", "SM_increment"):
        assert fixed["offset"][name] == (0. if reset else models["offset"][name])
    assert fixed["symbolic"]["temp_bounds"] == [0., float("inf")]
    assert fixed["symbolic"]["temp_bounds"] is not models["symbolic"]["temp_bounds"]
    assert fixed["two-state"]["expression"] == "a+b*T"
    assert not {"symbols", "variable_values", "unused"} & fixed["two-state"].keys()
    ts = np.array([300., 1000., 1800., 1811., 1812., 2500.])
    reference = prepare_fixed_energy_models(selected, models, reset_offsets=False)["models"]
    def cp(configuration):
        return hc._evaluate_heat_capacity([], {
            "models": configuration, "temperature_array": ts, "Cp_array": np.ones(len(ts)),
        })
    np.testing.assert_array_equal(cp(fixed), cp(reference))
    assert models == before
    assert selected.to_dict() == snapshot
    assert result["candidate_outcome"] == "converged"
    assert result["normalization_basis"] == BASIS
    assert result["assessment_status"] == "unapproved"


def test_original_definitions_required_not_staged_or_returned_models(inputs):
    models, selected = inputs
    staged = prepare_fixed_energy_models(selected, models, reset_offsets=True)["models"]
    with pytest.raises(ValueError, match="definitions do not match"):
        prepare_fixed_energy_models(selected, staged, reset_offsets=True)


@pytest.mark.parametrize("defect", ["missing_model", "missing_coefficient", "extra_coefficient"])
def test_coefficient_coverage_is_exact(inputs, defect):
    models, selected = inputs
    values = selected.to_dict()["coefficients"]
    if defect == "missing_model":
        del values["two-state"]
    elif defect == "missing_coefficient":
        del values["two-state"]["b"]
    else:
        values["two-state"]["extra"] = 1.
    with pytest.raises(ValueError, match="named coefficients do not cover"):
        prepare_fixed_energy_models(replace(selected, coefficients=values), models,
                                    reset_offsets=True)


def test_missing_expression_coefficient_definition_is_not_hidden():
    models = {"two-state": {"expression": "a+b*T", "a": [10000., "fix"]}}
    selected = candidate(models, {"two-state": {"a": 10000., "b": -3.}})
    with pytest.raises(ValueError, match="do not cover"):
        prepare_fixed_energy_models(selected, models, reset_offsets=False)


def test_invalid_and_nonconverged_candidates_are_distinct(inputs):
    models, selected = inputs
    with pytest.raises(ValueError, match="numerically valid"):
        prepare_fixed_energy_models(replace(selected, predictions=[float("nan")]),
                                    models, reset_offsets=True)
    failed = replace(selected, optimizer=replace(selected.optimizer, success=False,
                                               message="retained failure"))
    with pytest.raises(ValueError, match="acknowledgment"):
        prepare_fixed_energy_models(failed, models, reset_offsets=True)
    result = prepare_fixed_energy_models(failed, models, reset_offsets=True,
                                         acknowledge_nonconverged=True)
    assert result["candidate_outcome"] == "not_converged"
    assert failed.optimizer.message == "retained failure"
    assert failed.outcome == "not_converged"
    fixed = replace(selected, optimizer=OptimizerDiagnostics(
        False, None, None, "all-fixed", None,
    ))
    assert prepare_fixed_energy_models(fixed, models, reset_offsets=False)[
        "candidate_outcome"
    ] == "not_optimized"


def test_offset_aliases_and_no_invented_optional_terms():
    models = {"offset": {"enthalpy": [100., "fix"], "entropy": [10., "fix"]}}
    selected = candidate(models, {"offset": {"enthalpy": 100., "entropy": 10.}})
    result = prepare_fixed_energy_models(selected, models, reset_offsets=True)
    assert result["models"] == {"offset": {"enthalpy": [0., "fix"],
                                           "entropy": [0., "fix"]}}
    models["offset"]["HM"] = [1., "fix"]
    selected = candidate(models, {"offset": {"enthalpy": 100., "entropy": 10., "HM": 1.}})
    with pytest.raises(ValueError, match="duplicate offset aliases"):
        prepare_fixed_energy_models(selected, models, reset_offsets=True)


def test_unknown_models_are_not_dropped():
    models = {"unknown": {"a": [1., "fix"]}}
    selected = candidate(models, {"unknown": {"a": 1.}})
    with pytest.raises(NotImplementedError, match="Unknown Cp model"):
        prepare_fixed_energy_models(selected, models, reset_offsets=False)


@pytest.mark.parametrize("expression_factory", [str, sp.sympify, se.sympify])
@pytest.mark.parametrize("reverse", [False, True])
def test_properties_against_independent_temperature_dependent_formula(expression_factory, reverse):
    # Gap = a+b*T+c*T*log(T)+q*T**2. The second derivative term matters for Cp.
    named = {"a": 15000., "b": -5., "c": -1., "q": 0.001}
    if reverse:
        named = dict(reversed(list(named.items())))
    t = np.array([50., 300., 800., 1500., 2200.])
    r = 8.314472
    gap = 15000.-5.*t-t*np.log(t)+0.001*t*t
    population = np.exp(-np.logaddexp(0., gap/(r*t)))
    delta_h = 15000.+t-0.001*t*t
    g = -r*t*np.logaddexp(0., -gap/(r*t))
    expected = {
        "GM": g, "HM": population*delta_h,
        "SM": (population*delta_h-g)/t,
        "CPM": population*(1.-0.002*t)+population*(1.-population)*delta_h**2/(r*t*t),
    }
    result = evaluate_twostate_baseline(
        t, expression=expression_factory("q*T**2+c*T*log(T)+b*T+a"),
        coefficients=named, normalization_basis=BASIS,
    )
    for output, values in expected.items():
        # The unchanged log(1+exp(...)) energy helper loses relative precision
        # for negligible low-T G. Bound absolute roundoff in physical units too.
        np.testing.assert_allclose(result["properties"][output], values,
                                   rtol=1e-11, atol=1e-12)
    assert result["temperature"] == t.tolist()
    assert result["coefficients"] == named
    assert result["scope"] == "two_state_contribution_only_not_total_phase_thermodynamics"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("gap", [0., 15000., -15000.])
def test_constant_gap_and_zero_gap_entropy(gap):
    t = np.array([300., 1000.])
    r = 8.314472
    result = evaluate_twostate_baseline(t, expression=str(gap), coefficients={},
                                       normalization_basis=BASIS)["properties"]
    fraction = 1./(1.+np.exp(gap/(r*t)))
    np.testing.assert_allclose(result["HM"], fraction*gap)
    np.testing.assert_allclose(result["CPM"], fraction*(1.-fraction)*gap**2/(r*t*t))
    if gap == 0.:
        np.testing.assert_allclose(result["SM"], r*np.log(2.))


def test_assumed_symbols_and_inputs_are_not_mutated():
    a, b = sp.symbols("a b", real=True)
    t = sp.Symbol("T", positive=True)
    named = {"b": -3.2, "a": 11000.}
    original = deepcopy(named)
    actual = evaluate_twostate_baseline([300., 1000.], expression=a+b*t,
                                       coefficients=named, normalization_basis=BASIS)
    expected = evaluate_twostate_baseline([300., 1000.], expression="a+b*T",
                                         coefficients=named, normalization_basis=BASIS)
    assert actual["properties"] == expected["properties"]
    assert named == original


@pytest.mark.parametrize("target", [
    {"phase": "FCC_A1", "constituent_array": [["FE"], ["VA"]]},
    {"phase": "SYNTH", "constituent_array": [["AL"], ["NI"]]},
])
def test_preparation_does_not_infer_unary_or_compound_reference_mapping(inputs, target):
    models, selected = inputs
    provenance = selected.to_dict()["provenance"]
    provenance["caller"] = {"target": target}
    selected = replace(selected, provenance=provenance)
    result = prepare_fixed_energy_models(selected, models, reset_offsets=True)
    assert result["models"]["two-state"]["a"] == [11000., "fix"]
    assert selected.provenance["caller"]["target"]["phase"] == target["phase"]
    assert "registry" not in result


def test_nonfinite_results_are_not_sanitized(monkeypatch):
    from libreCalphad.models import energy as en

    monkeypatch.setattr(en, "_twostate_gibbs", lambda *args, **kwargs: se.nan)
    with pytest.raises(ValueError, match="(Nonfinite|Undefined) two-state GM"):
        evaluate_twostate_baseline([300.], expression="a", coefficients={"a": 1.},
                                   normalization_basis=BASIS)


@pytest.mark.parametrize("expression", ["a+P*T", "a+b*T"])
def test_preparation_rejects_pressure_or_missing_names(expression):
    models = {"two-state": {"expression": expression, "a": [1., "fix"]}}
    selected = candidate(models, {"two-state": {"a": 1.}})
    with pytest.raises(ValueError, match="pressure|do not cover"):
        prepare_fixed_energy_models(selected, models, reset_offsets=False)


@pytest.mark.parametrize("expression", [None, [1., 2.]])
def test_malformed_expressions_fail_explicitly(expression):
    models = {"two-state": {"expression": expression}}
    selected = candidate(models, {"two-state": {}})
    with pytest.raises(ValueError, match="scalar symbolic expression"):
        prepare_fixed_energy_models(selected, models, reset_offsets=False)
    with pytest.raises(ValueError, match="scalar symbolic expression"):
        evaluate_twostate_baseline([300.], expression=expression, coefficients={},
                                   normalization_basis=BASIS)


@pytest.mark.parametrize("factory", [sp.sympify, se.sympify])
def test_preparation_preserves_expression_representation(factory):
    expression = factory("a+b*T")
    models = {"two-state": {"expression": expression, "a": [10000., "fit"],
                            "b": [-3., "fix"]}}
    selected = candidate(models, {"two-state": {"a": 11000., "b": -3.2}})
    result = prepare_fixed_energy_models(selected, models, reset_offsets=True)
    assert isinstance(result["models"]["two-state"]["expression"], type(expression))
    assert result["models"]["two-state"]["expression"] == expression


@pytest.mark.parametrize("reset", [None, 1, "yes"])
def test_reset_policy_must_be_explicit_boolean(inputs, reset):
    models, selected = inputs
    with pytest.raises(TypeError, match="must be boolean"):
        prepare_fixed_energy_models(selected, models, reset_offsets=reset)


@pytest.mark.parametrize("value", [float("inf"), True, [1.]])
def test_malformed_increment_cache_is_not_silently_reset(inputs, value):
    models, selected = inputs
    models["offset"]["HM_increment"] = value
    provenance = selected.to_dict()["provenance"]
    provenance["model_configuration"] = _model_snapshot(models)
    selected = replace(selected, provenance=provenance)
    with pytest.raises(ValueError, match="HM_increment must be a finite scalar"):
        prepare_fixed_energy_models(selected, models, reset_offsets=True)


def test_real_candidate_prediction_reconstruction_without_refitting(monkeypatch):
    ts = np.array([300., 600., 1000.])
    models = {"two-state": {"expression": "a+b*T", "a": [11000., "fix"],
                            "b": [-3.2, "fix"]}}
    data = pd.DataFrame({"temperature": ts, "Cp": [1., 2., 3.]})
    selected = fit_heat_capacity_candidate(data, models, normalization_basis=BASIS)
    def forbidden(*args, **kwargs):
        raise AssertionError("No refitting or legacy Cp sanitization allowed")
    monkeypatch.setattr(hc, "_twostate_Cp", forbidden)
    monkeypatch.setattr(hc, "fit_heat_capacity", forbidden)
    prepared = prepare_fixed_energy_models(selected, models, reset_offsets=True)
    fixed = prepared["models"]["two-state"]
    result = evaluate_twostate_baseline(
        ts, expression=fixed["expression"], coefficients=selected.coefficients["two-state"],
        normalization_basis=BASIS,
    )
    np.testing.assert_allclose(result["properties"]["CPM"], selected.predictions, rtol=1e-12)
    # The existing export gate must remain closed until nonstable/native support.
    with pytest.raises(NotImplementedError, match="two-state"):
        _export_models(selected.to_dict(), models)


@pytest.mark.parametrize("ts", [[], 300., [[300.]], [0.], [-1.], [float("nan")],
                                 [float("inf")], [True, 300.], ["300"]])
def test_bad_temperatures_fail_explicitly(ts):
    with pytest.raises(ValueError, match="[Tt]emperatures"):
        evaluate_twostate_baseline(ts, expression="a", coefficients={"a": 1.},
                                   normalization_basis=BASIS)


@pytest.mark.parametrize("value,error", [(True, TypeError), ([1.], TypeError),
                                        (float("inf"), ValueError), (float("nan"), ValueError)])
def test_bad_coefficients_fail_explicitly(value, error):
    with pytest.raises(error, match="coefficient.*a"):
        evaluate_twostate_baseline([300.], expression="a", coefficients={"a": value},
                                   normalization_basis=BASIS)


@pytest.mark.parametrize("expression,coefficients,match", [
    ("a+b*T", {"a": 1.}, "Missing.*b"),
    ("a+P*T", {"a": 1.}, "pressure"),
    ("log(T-500)", {}, "two-state.*T=300"),
    ("1/(T-300)", {}, "two-state.*T=300"),
])
def test_missing_pressure_and_undefined_evaluations(expression, coefficients, match):
    with pytest.raises(ValueError, match=match):
        evaluate_twostate_baseline([300.], expression=expression,
                                   coefficients=coefficients, normalization_basis=BASIS)


def test_import_is_lightweight_and_evaluation_never_loads_plugins():
    code = '''
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    scientific = True
    def find_spec(self, fullname, *args):
        blocked = {'espei', 'refstate'}
        if self.scientific:
            blocked |= {'numpy', 'pandas', 'sympy', 'symengine', 'scipy', 'pycalphad', 'matplotlib'}
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Unexpected import: ' + fullname)
block = Block()
sys.meta_path.insert(0, block)
from libreCalphad.fitting import evaluate_twostate_baseline, prepare_fixed_energy_models
block.scientific = False
from libreCalphad.fitting import CandidateFit, FitObjective, OptimizerDiagnostics
models = {'two-state': {'expression': 'a+T*b', 'a': [10000., 'fit'], 'b': [-3., 'fix']}}
candidate = CandidateFit(
    coefficients={'two-state': {'a': 11000., 'b': -3.2}},
    objective=FitObjective('supplied', 'supplied synthetic objective', '1'),
    objective_value=0., predictions=[1.],
    optimizer=OptimizerDiagnostics(False, None, None, 'all fixed', None),
    provenance={'model_configuration': models, 'normalization_basis': 'declared molar basis'},
)
prepare_fixed_energy_models(candidate, models, reset_offsets=True)
evaluate_twostate_baseline([300.], expression='a+T*b', coefficients={'a': 11000., 'b': -3.2},
                           normalization_basis='declared molar basis')
'''
    subprocess.run([sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True)
