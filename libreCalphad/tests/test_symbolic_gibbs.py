"""Named symbolic Gibbs bindings with independent thermodynamic expectations."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from pycalphad import Database, Model, variables as v
import pytest
import symengine as se
import sympy as sp

from libreCalphad.models import energy as en
from libreCalphad.models import heat_capacity as hc
from libreCalphad.models.utilities import identify_variables


@pytest.fixture(params=["string", "sympy", "symengine"])
def expression_factory(request):
    return {"string": lambda text: text, "sympy": sp.sympify,
            "symengine": se.sympify}[request.param]


def polynomial_properties(temperatures):
    """Cp=7+0.03*T+2e-5*T**2 with zero added integration constants."""
    temperatures = np.asarray(temperatures)
    enthalpy = (7. * temperatures + 0.03 * temperatures**2 / 2
                + 2e-5 * temperatures**3 / 3)
    entropy = (7. * np.log(temperatures) + 0.03 * temperatures
               + 2e-5 * temperatures**2 / 2)
    return {"GM": enthalpy - temperatures * entropy, "HM": enthalpy, "SM": entropy,
            "CPM": 7. + 0.03 * temperatures + 2e-5 * temperatures**2}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("text", ["c+slope*T+q*T**2", "q*T**2+T*slope+c"])
def test_named_numeric_and_symbolic_gibbs_match_independent_properties(
    expression_factory, reverse, text,
):
    expression = expression_factory(text)
    coefficients = {"c": 7., "slope": 0.03, "q": 2e-5}
    if reverse:
        coefficients = dict(reversed(list(coefficients.items())))
    before = deepcopy(coefficients)
    temperatures = np.array([100., 300., 600., 1000.])
    expected = polynomial_properties(temperatures)
    kwargs = {"Cp_expression": expression, "coefficients": coefficients,
              "temp_bounds": (0., 1000.)}
    actual = en._symbolic_gibbs(temperatures, **kwargs)
    np.testing.assert_allclose(actual, expected["GM"], rtol=1e-13, atol=0.)
    scalar = [en._symbolic_gibbs(t, **kwargs) for t in temperatures]
    np.testing.assert_allclose(scalar, expected["GM"], rtol=1e-13, atol=0.)
    gibbs = en._symbolic_gibbs(300., ret_expr=True, **kwargs)
    temperature = se.Symbol("T")
    assert gibbs.free_symbols == {temperature}
    expressions = {"GM": gibbs, "HM": gibbs-temperature*gibbs.diff(temperature),
                   "SM": -gibbs.diff(temperature),
                   "CPM": -temperature*gibbs.diff(temperature, 2)}
    for name, property_expression in expressions.items():
        values = [float(property_expression.subs({temperature: float(t)}))
                  for t in temperatures]
        np.testing.assert_allclose(values, expected[name], rtol=1e-13, atol=0.)
    assert coefficients == before


@pytest.mark.parametrize("text,coefficients,capacity", [
    ("capacity", {"capacity": 40.}, 40.), ("40", {}, 40.), ("0", {}, 0.),
])
def test_constant_cp_needs_no_temperature_symbol(
    expression_factory, text, coefficients, capacity,
):
    expression = expression_factory(text)
    temperatures = np.array([100., 300., 1000.])
    expected = capacity * temperatures * (1. - np.log(temperatures))
    actual = en._symbolic_gibbs(
        temperatures, Cp_expression=expression, temp_bounds=(0., np.inf),
        coefficients=coefficients,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.)
    gibbs = en._symbolic_gibbs(
        300., Cp_expression=expression, temp_bounds=(0., np.inf),
        coefficients=coefficients, ret_expr=True,
    )
    temperature = se.Symbol("T")
    actual_capacity = float(
        (-temperature*gibbs.diff(temperature, 2)).subs({temperature: 300.})
    )
    assert actual_capacity == pytest.approx(capacity)


def test_antiderivative_affine_terms_are_not_silently_removed():
    temperatures = np.array([100., 300., 600.])
    actual = en._symbolic_gibbs(
        temperatures, Cp_expression="a/T", coefficients={"a": 3.},
        temp_bounds=(0., 1000.),
    )
    # Integral(Cp)=3*log(T), integral(Cp/T)=-3/T; the constant +3 remains in G.
    np.testing.assert_allclose(actual, 3.*(np.log(temperatures)+1.), rtol=1e-13)


@pytest.mark.parametrize("exponent", [-1, 0, 1])
def test_named_exponents_select_integrated_special_cases(exponent):
    temperatures = np.array([100., 300., 600.])
    if exponent == -1:
        expected = 3.*(np.log(temperatures)+1.)
    elif exponent == 0:
        expected = 3.*temperatures*(1.-np.log(temperatures))
    else:
        expected = -3.*temperatures**2/2
    actual = en._symbolic_gibbs(
        temperatures, Cp_expression="a*T**exponent", coefficients={"exponent": exponent,
                                                                 "a": 3.},
        temp_bounds=(0., 1000.),
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def test_piecewise_cp_preserves_integrated_branch_constants(expression_factory):
    expression = expression_factory("Piecewise((a*T, T <= 500), (b*T, True))")
    temperatures = np.array([100., 300., 600., 900.])
    expected = np.where(
        temperatures <= 500, -0.01*temperatures**2/2,
        -0.03*temperatures**2/2 + (0.01-0.03)*500**2/2
        - (0.01-0.03)*500*temperatures,
    )
    actual = en._symbolic_gibbs(
        temperatures, Cp_expression=expression, coefficients={"b": 0.03, "a": 0.01},
        temp_bounds=(0., 1000.),
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.)


def test_actual_temperature_and_coefficient_symbols_with_assumptions():
    temperature = sp.Symbol("T", positive=True)
    coefficient = sp.Symbol("slope", real=True)
    expression = coefficient*temperature
    actual = en._symbolic_gibbs(
        [100., 300.], Cp_expression=expression, coefficients={"slope": 0.03},
        temp_bounds=(0., 1000.),
    )
    np.testing.assert_allclose(actual, [-150., -1350.], rtol=1e-13)


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_masks_keep_lower_exclusive_upper_inclusive_semantics(container):
    actual = en._symbolic_gibbs(
        container([0., 100., 300., 600., 600.001]), Cp_expression="slope*T",
        coefficients={"slope": 0.03}, temp_bounds=(100., 600.),
    )
    np.testing.assert_allclose(actual, [0., 0., -1350., -5400., 0.])
    for temp, active in ((100., False), (600., True), (600.001, False)):
        result = en._symbolic_gibbs(
            temp, Cp_expression="slope*T", coefficients={"slope": 0.03},
            temp_bounds=(100., 600.), ret_expr=True,
        )
        assert (result != 0) is active


@pytest.mark.parametrize("temperatures", [np.float32(300), [], [[100., 300.]]])
def test_numeric_dispatch_preserves_array_shape(temperatures):
    array = np.asarray(temperatures)
    actual = en._symbolic_gibbs(
        temperatures, Cp_expression="a*T", coefficients={"a": 2.},
        temp_bounds=(0., 1000.),
    )
    assert np.shape(actual) == array.shape
    np.testing.assert_allclose(actual, -array**2)


def test_signed_infinite_bounds_are_not_replaced_with_finite_cutoffs():
    models = {"symbolic": {"expression": "a*T", "a": [2.],
                           "temp_bounds": [-np.inf, np.inf]}}
    before = deepcopy(models)
    expression = en.create_espei_custom_refstate_stable(models)
    temperature = se.Symbol("T")
    for value in (300., 12000.):
        assert float(expression.subs({temperature: value})) == pytest.approx(-value**2)
        assert en._symbolic_gibbs(
            value, Cp_expression="a*T", coefficients={"a": 2.},
            temp_bounds=(-np.inf, np.inf),
        ) == pytest.approx(-value**2)
    assert models == before


@pytest.mark.parametrize("reverse", [False, True])
def test_reference_builder_uses_only_named_values(expression_factory, reverse):
    parameters = {"c": [7., "fit", 99], "slope": [0.03], "q": [2e-5, "fix"]}
    if reverse:
        parameters = dict(reversed(list(parameters.items())))
    models = {
        "symbolic": {"expression": expression_factory("c+slope*T+q*T**2"),
                     "temp_bounds": [0., 1000.], **parameters,
                     "symbols": ["WRONG"], "variable_values": [999., 888., 777.]},
        "offset": {"HM": [100., "fix"], "SM": [2., "fix"]},
    }
    before = deepcopy(models)
    gibbs = en.create_espei_custom_refstate_stable(models)
    temperature = se.Symbol("T")
    temperatures = np.array([100., 300., 999.999])
    expected = polynomial_properties(temperatures)
    for expression, values in (
        (gibbs, expected["GM"]+100.-2.*temperatures),
        (gibbs-temperature*gibbs.diff(temperature), expected["HM"]+100.),
        (-gibbs.diff(temperature), expected["SM"]+2.),
        (-temperature*gibbs.diff(temperature, 2), expected["CPM"]),
    ):
        actual = [float(expression.subs({temperature: float(t)})) for t in temperatures]
        np.testing.assert_allclose(actual, values, rtol=1e-12, atol=0.)
    assert models == before


@pytest.mark.parametrize("constituents,ratios,normalization", [
    ((("AL",),), (1,), 1.),
    ((("AL",), ("NI",)), (1, 1), 2.),
])
def test_isolated_unary_and_compound_model_properties_before_after_xml(
    tmp_path, constituents, ratios, normalization,
):
    # Explicit formula-unit basis; Model divides by the declared sum of site ratios.
    models = {
        "symbolic_low": {"expression": "c+slope*T+q*T**2",
                         "temp_bounds": [0., 1000.],
                         "q": [2e-5], "c": [7.], "slope": [0.03]},
        "symbolic_high": {"expression": "capacity", "temp_bounds": [1000., 2000.],
                          "capacity": [40.]},
    }
    db = Database()
    components = [array[0] for array in constituents]
    db.elements.update(components)
    db.species.update(v.Species(name) for name in components)
    db.add_phase("SYNTH", {}, ratios)
    db.add_phase_constituents("SYNTH", constituents)
    db.symbols["GSYN"] = en.create_espei_custom_refstate_stable(models)
    # A test-only reference consumer, not an alternate live export workflow.
    db.add_parameter("G", "SYNTH", constituents, 0, se.Symbol("GSYN"))
    path = tmp_path / "synthetic.xml"
    db.to_file(path)
    loaded = Database(path)
    for database in (db, loaded):
        # Raw masks survive XML. Model may extrapolate outside the outer domain;
        # do not confuse a raw fallback with a property-domain validity guarantee.
        assert float(database.symbols["GSYN"].subs({v.T: 2000.001})) == 0.
        model = Model(database, components, "SYNTH")
        for temperature in (100., 300., 999.999, 1000., 1000.001, 1999.999):
            conditions = {v.T: temperature, **{
                v.SiteFraction("SYNTH", index, array[0]): 1.
                for index, array in enumerate(constituents)
            }}
            if temperature < 1000.:
                expected = polynomial_properties(temperature)
            else:
                expected = {"GM": 40.*temperature*(1.-np.log(temperature)),
                            "HM": 40.*temperature, "SM": 40.*np.log(temperature),
                            "CPM": 40.}
            for name, value in expected.items():
                actual = float(getattr(model, name).subs(conditions))
                assert actual == pytest.approx(
                    value/normalization, rel=1e-10, abs=1e-10,
                )
    # Compare the Cp fitter's declared formula on the same interior rows/basis.
    temperatures = np.array([100., 300., 999.999])
    fitted_cp = hc._symbolic_Cp(
        temperatures, expression="c+slope*T+q*T**2",
        coefficients={"c": 7., "slope": 0.03, "q": 2e-5}, temp_bounds=(0., 1000.),
    )
    np.testing.assert_allclose(fitted_cp, polynomial_properties(temperatures)["CPM"])


@pytest.mark.parametrize("coefficients,error,match", [
    ({}, ValueError, "Missing symbolic Gibbs coefficients"),
    ([], TypeError, "named mapping"),
    ({"c": True}, TypeError, "scalar numeric"),
    ({"c": [40.]}, TypeError, "scalar numeric"),
    ({"c": np.nan}, ValueError, "finite"),
    ({"c": np.inf}, ValueError, "finite"),
    ({"c": -np.inf}, ValueError, "finite"),
])
def test_unavailable_named_values_are_rejected(coefficients, error, match):
    with pytest.raises(error, match=match):
        en._symbolic_gibbs(300., Cp_expression="c", coefficients=coefficients,
                           temp_bounds=(0., 1000.))


@pytest.mark.parametrize("values,match", [
    ({}, "requires a named coefficient"), ({"c": []}, "requires a value sequence"),
    ({"c": 40.}, "requires a value sequence"),
    ({"c": np.array(40.)}, "requires a value sequence"),
    ({"c": np.array([[40.]])}, "requires a value sequence"),
    ({"c": [np.inf]}, "must be finite"),
])
def test_reference_builder_rejects_missing_or_invalid_named_values(values, match):
    models = {"symbolic": {"expression": "c", "temp_bounds": [0., 1000.], **values}}
    with pytest.raises(ValueError, match=match):
        en.create_espei_custom_refstate_stable(models)


def test_pressure_and_ambiguous_names_are_rejected(expression_factory):
    expression = expression_factory("c+P*T")
    with pytest.raises(ValueError, match="pressure-dependent"):
        en._symbolic_gibbs(300., Cp_expression=expression, coefficients={"c": 40.},
                           temp_bounds=(0., 1000.))
    with pytest.raises(ValueError, match="pressure-dependent"):
        en.create_espei_custom_refstate_stable({"symbolic": {
            "expression": expression, "c": [40.], "temp_bounds": [0., 1000.],
        }})
    a, other_a = sp.Symbol("a"), sp.Symbol("a", positive=True)
    with pytest.raises(ValueError, match="unique symbols"):
        en._symbolic_gibbs(300., Cp_expression=a+other_a, coefficients={"a": 40.},
                           temp_bounds=(0., 1000.))


def test_conflicting_bindings_and_missing_explicit_inputs_fail():
    with pytest.raises(ValueError, match="not both"):
        en._symbolic_gibbs(300., [40.], "c", (0., 1000.), coefficients={"c": 40.})
    with pytest.raises(ValueError, match="coefficient count"):
        en._symbolic_gibbs(300., [], "c", (0., 1000.))
    with pytest.raises(ValueError, match="requires a Cp expression"):
        en._symbolic_gibbs(300., temp_bounds=(0., 1000.))
    with pytest.raises(ValueError, match="requires two temperature bounds"):
        en._symbolic_gibbs(300., Cp_expression="40", coefficients={})
    with pytest.raises(ValueError, match="scalar temperature branch selector"):
        en._symbolic_gibbs([300.], Cp_expression="40", coefficients={},
                           temp_bounds=(0., 1000.), ret_expr=True)
    with pytest.raises(ValueError, match="two explicit temperature bounds"):
        en.create_espei_custom_refstate_stable({"symbolic": {"expression": "40"}})


def test_positional_compatibility_including_constant_without_t():
    expression = sp.sympify("c+slope*T")
    named = {"c": 7., "slope": 0.03}
    values = [named[str(symbol)] for symbol in expression.free_symbols
              if str(symbol) != "T"]
    before = list(values)
    actual = en._symbolic_gibbs([100., 300.], values, expression, (0., 1000.))
    expected = 7.*np.array([100., 300.])*(1.-np.log([100., 300.]))
    expected -= 0.03*np.array([100., 300.])**2/2
    np.testing.assert_allclose(actual, expected, rtol=1e-13)
    assert values == before
    assert en._symbolic_gibbs(300., [40.], "capacity", (0., 1000.)) == pytest.approx(
        40.*300.*(1.-np.log(300.)),
    )
    # The old utility remains callable; production Cp/Gibbs paths no longer use it.
    a, temperature, b = se.symbols("a T b")
    assert identify_variables([a, temperature, b], [2., 3.], 300.) == [2., 300., 3.]


def test_documented_named_gibbs_example_executes():
    repository = Path(__file__).resolve().parents[2]
    guide = (repository / "docs/unary-reference-state-export.md").read_text()
    example = guide.split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {}
    exec(compile(example, "named-gibbs-example", "exec"), namespace)
    expression = namespace["gibbs"]
    temperature = se.Symbol("T")
    assert float(expression.subs({temperature: 300.})) == pytest.approx(
        40.*300.*(1.-np.log(300.)),
    )
