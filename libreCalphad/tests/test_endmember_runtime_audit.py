"""Synthetic runtime tables only: never import/discover a live reference plugin."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import symengine as se
import sympy as sp

from libreCalphad.databases.endmember_audit import (
    AuditCheck,
    EndmemberTarget,
    audit_endmember_export,
)
from libreCalphad.databases.endmember_runtime_audit import compare_runtime_reference


def model_expression(entry):
    temperature = sp.Symbol("T")
    model = entry["symbolic"]
    return sp.Piecewise(
        (model["a"][0] * temperature,
         sp.And(temperature > 0, temperature < model["upper"][0])),
        (0, True),
    )


def alias_expression(alias):
    temperature = sp.Symbol("T")
    return sp.Piecewise(
        (sp.Symbol(alias), sp.And(temperature > 0, temperature < 10000)),
        (0, True),
    )


@pytest.fixture(params=[
    ("BCC_A2", (("FE",), ("VA",)), "FE", "FE"),
    ("B2", (("AL",), ("NI",)), "compound", ("B2", (("AL",), ("NI",)))),
])
def case(request):
    phase, constituents, source_key, runtime_key = request.param
    check = AuditCheck("runtime.reference", EndmemberTarget(phase, constituents))
    registry = {
        source_key: {"symbolic": {"a": [2, "fit", 7], "upper": [1000, "fix"]}},
        "unrelated": {"anything": 123},
    }
    runtime = {runtime_key: model_expression(registry[source_key])}
    options = {
        "registry_key": source_key, "runtime_key": runtime_key,
        "runtime_name": "synthetic.plugin.stable",
        "build_expected": model_expression,
        "expectation_basis": "synthetic a*T, 0<T<upper; no normalization",
        "comparison": "symbolic_structure",
    }
    return check, registry, runtime, options


def compare(case, **overrides):
    check, registry, runtime, options = case
    return compare_runtime_reference(check, registry, runtime, **(options | overrides))


def test_matching_model_reports_detached_serializable_expression_evidence(case):
    check, registry, runtime, options = case
    before = deepcopy((registry, runtime))
    result = compare(case)
    assert result.status == "passed"
    assert result.code == "RUNTIME_REFERENCE_MATCH"
    assert result.expected == result.observed
    assert "Piecewise" in result.expected["structure"]
    assert result.evidence["source_kind"] == "models"
    assert result.evidence["runtime_name"] == options["runtime_name"]
    assert result.evidence["expectation_basis"] == options["expectation_basis"]
    assert result.evidence["comparison"] == "symbolic_structure"
    report = audit_endmember_export([check], [result])
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert (registry, runtime) == before
    registry[options["registry_key"]]["symbolic"]["a"][0] = 99
    report["findings"][0]["expected"]["text"] = "changed"
    assert result.expected == result.observed
    assert compare(case).status == "failed"


@pytest.mark.parametrize("parameter,value", [("a", 3), ("upper", 1200)])
def test_stale_coefficients_and_piecewise_boundaries_are_detected(
    case, parameter, value
):
    _, registry, _, options = case
    registry[options["registry_key"]]["symbolic"][parameter][0] = value
    result = compare(case)
    assert result.status == "failed"
    assert result.code == "RUNTIME_REFERENCE_MISMATCH"
    assert result.severity == "error"
    assert result.expected != result.observed
    assert "may indicate" in result.message  # Do not diagnose caching as fact.


def test_metadata_changes_are_not_expression_changes(case):
    _, registry, _, options = case
    entry = registry[options["registry_key"]]
    entry["symbolic"]["a"][1:] = ["fix"]
    entry["symbolic"]["variable_values"] = [999]
    entry["Cp_fits.x"] = [888]
    assert compare(case).status == "passed"


def test_runtime_missing_key_fails_only_after_establishing_expectation(case):
    check, registry, _, options = case
    result = compare_runtime_reference(check, registry, {}, **options)
    assert result.code == "RUNTIME_ENTRY_MISSING"
    assert result.status == "failed"
    assert result.expected["text"]
    assert result.observed is None
    assert result.evidence["runtime_entry_present"] is False


def test_missing_registry_source_is_not_a_runtime_pass_or_failure(case):
    check, _, runtime, options = case
    result = compare_runtime_reference(check, {}, runtime, **options)
    assert result.code == "RUNTIME_SOURCE_ENTRY_MISSING"
    assert result.status == "not_checked"
    assert result.evidence["registry_entry_present"] is False


@pytest.mark.parametrize("missing", ["registry", "runtime", "both"])
def test_unavailable_inputs_do_not_invoke_builder(case, missing):
    check, registry, runtime, options = case
    def unexpected_builder(entry):
        pytest.fail("Builder must not run without both input dictionaries.")
    options["build_expected"] = unexpected_builder
    result = compare_runtime_reference(
        check, None if missing in ("registry", "both") else registry,
        None if missing in ("runtime", "both") else runtime, **options,
    )
    assert result.code == "RUNTIME_INPUT_NOT_SUPPLIED"
    assert result.status == "not_checked"


@pytest.mark.parametrize("key", ["registry_key", "runtime_key"])
def test_missing_explicit_mapping_is_unsupported(case, key):
    result = compare(case, **{key: None})
    assert result.code == "RUNTIME_MAPPING_UNSUPPORTED"
    report = audit_endmember_export([result.check], [result])
    assert report["summary"]["status"] == "incomplete"
    assert report["summary"]["complete"] is False


@pytest.mark.parametrize("entry", [None, True, 123, [], "", "  "])
def test_unsupported_source_shapes_never_pass(case, entry):
    _, registry, _, options = case
    registry[options["registry_key"]] = entry
    result = compare(case)
    assert result.code == "RUNTIME_SOURCE_ENTRY_UNSUPPORTED"
    assert result.status == "unsupported"


def test_builder_required_and_not_implemented_does_not_become_missing_runtime(case):
    check, registry, _, options = case
    result = compare(case, build_expected=None)
    assert result.code == "RUNTIME_BUILDER_UNSUPPORTED"
    assert result.status == "unsupported"
    def unsupported_builder(entry):
        raise NotImplementedError("synthetic unsupported model")
    result = compare_runtime_reference(
        check, registry, {}, **(options | {"build_expected": unsupported_builder})
    )
    assert result.status == "unsupported"
    assert result.code == "RUNTIME_BUILDER_UNSUPPORTED"


def test_unexpected_builder_errors_propagate(case):
    def broken_builder(entry):
        raise KeyError("required-coefficient")
    with pytest.raises(KeyError, match="required-coefficient"):
        compare(case, build_expected=broken_builder)


def test_builder_receives_copy_not_live_registry_data(case):
    _, registry, _, _ = case
    before = deepcopy(registry)
    def mutating_builder(entry):
        expression = model_expression(entry)
        entry["symbolic"]["a"][0] = 999
        return expression
    assert compare(case, build_expected=mutating_builder).status == "passed"
    assert registry == before


@pytest.mark.parametrize("lower", [0, -float("inf")])
def test_builder_receives_numeric_infinite_bounds_and_preserves_relational_masks(
    case, lower
):
    _, registry, runtime, options = case
    entry = registry[options["registry_key"]]
    entry["symbolic"]["temp_bounds"] = [lower, float("inf")]
    temperature = sp.Symbol("T")
    expression = sp.Piecewise(
        (2 * temperature, sp.And(temperature > lower, temperature < sp.oo)),
        (0, True),
    )
    runtime[options["runtime_key"]] = expression
    before = deepcopy(registry)
    def builder(source):
        assert source["symbolic"]["temp_bounds"] == [lower, float("inf")]
        source["symbolic"]["temp_bounds"][1] = 5000
        return expression
    result = compare(case, build_expected=builder)
    assert result.status == "passed"
    assert "oo" in result.expected["text"]
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == result.to_dict()
    assert registry == before
    runtime[options["runtime_key"]] = expression.xreplace({sp.oo: sp.Integer(5000)})
    assert compare(case, build_expected=builder).status == "failed"


def test_existing_gibbs_builder_supports_unbounded_model_sources(case):
    from libreCalphad.models.energy import create_espei_custom_refstate_stable

    _, registry, runtime, options = case
    registry[options["registry_key"]] = {
        "symbolic": {"expression": "a*T", "a": [2], "temp_bounds": [0, float("inf")]},
    }
    runtime[options["runtime_key"]] = create_espei_custom_refstate_stable(
        registry[options["registry_key"]]
    )
    result = compare(case, build_expected=create_espei_custom_refstate_stable)
    assert result.status == "passed"


@pytest.mark.parametrize("value", [sp.oo, -sp.oo, sp.nan, sp.zoo])
def test_infinite_relational_endpoints_do_not_allow_nonfinite_branch_values(
    case, value
):
    temperature = sp.Symbol("T")
    expression = sp.Piecewise(
        (value, sp.And(temperature > 0, temperature < sp.oo)), (0, True),
    )
    with pytest.raises(ValueError, match="nonfinite"):
        compare(case, build_expected=lambda entry: expression)


@pytest.mark.parametrize("backend", ["sympy", "symengine"])
def test_aliases_compare_full_wrappers_with_explicit_keys(case, backend):
    check, _, _, options = case
    registry = {"explicit-alias": "GHSEREXAMPLE"}
    expected = alias_expression("GHSEREXAMPLE")
    runtime = {
        ("explicit", "phase"): expected if backend == "sympy" else se.sympify(expected)
    }
    result = compare_runtime_reference(
        check, registry, runtime, **(options | {
            "registry_key": "explicit-alias", "runtime_key": ("explicit", "phase"),
            "build_expected": alias_expression,
            "expectation_basis": "synthetic alias, 0<T<10000; zero otherwise",
        }),
    )
    assert result.status == "passed"
    assert result.evidence["source_kind"] == "alias"
    assert result.evidence["runtime_key"] == ["explicit", "phase"]


@pytest.mark.parametrize("kind", [
    "wrong_symbol", "bare_symbol", "wrong_mask", "wrong_endpoint",
])
def test_alias_symbol_and_masks_cannot_be_silently_resolved_or_discarded(case, kind):
    check, _, _, options = case
    temperature = sp.Symbol("T")
    symbol = sp.Symbol("GHSEREXAMPLE")
    if kind == "wrong_symbol":
        observed = alias_expression("GHSEROTHER")
    elif kind == "bare_symbol":
        observed = symbol
    elif kind == "wrong_mask":
        condition = sp.And(temperature > 0, temperature < 9000)
        observed = sp.Piecewise((symbol, condition), (0, True))
    else:
        condition = sp.And(temperature >= 0, temperature < 10000)
        observed = sp.Piecewise((symbol, condition), (0, True))
    result = compare_runtime_reference(
        check, {"alias": "GHSEREXAMPLE"}, {"runtime": observed}, **(options | {
            "registry_key": "alias", "runtime_key": "runtime",
            "build_expected": alias_expression,
        }),
    )
    assert result.status == "failed"


@pytest.mark.parametrize("side", ["expected", "observed"])
@pytest.mark.parametrize("value", [
    None, True, "T + 1", {"expression": "T"}, object(), sp.true,
])
def test_unsupported_symbolic_objects_are_not_parsed_or_stringified(case, side, value):
    _, _, runtime, options = case
    if side == "observed":
        runtime[options["runtime_key"]] = value
        result = compare(case)
    else:
        result = compare(case, build_expected=lambda entry: value)
    assert result.status == "unsupported"
    assert result.code == "RUNTIME_EXPRESSION_UNSUPPORTED"
    assert result.evidence["unsupported_side"] == side


@pytest.mark.parametrize("side", ["expected", "observed"])
@pytest.mark.parametrize("value", [
    float("nan"), float("inf"), -float("inf"), sp.oo, -sp.oo, sp.nan, sp.zoo,
    sp.Symbol("T") + sp.oo, se.oo, se.nan,
])
def test_nonfinite_symbolic_values_cannot_produce_a_pass(case, side, value):
    _, _, runtime, options = case
    with pytest.raises(ValueError, match="nonfinite"):
        if side == "expected":
            compare(case, build_expected=lambda entry: value)
        else:
            runtime[options["runtime_key"]] = value
            compare(case)


def test_structure_mode_is_not_algebraic_equivalence_or_sampling(case):
    _, _, runtime, options = case
    temperature = sp.Symbol("T")
    expected = (temperature + 1)**2
    runtime[options["runtime_key"]] = sp.expand(expected)
    result = compare(case, build_expected=lambda entry: expected)
    assert result.status == "failed"
    assert sp.simplify(expected - runtime[options["runtime_key"]]) == 0


def test_symbol_assumptions_are_visible_in_structure_evidence(case):
    _, _, runtime, options = case
    runtime[options["runtime_key"]] = sp.Symbol("T", positive=True)
    result = compare(case, build_expected=lambda entry: sp.Symbol("T"))
    assert result.status == "failed"
    assert result.expected["text"] == result.observed["text"]
    assert result.expected["structure"] != result.observed["structure"]


def test_normalized_comparison_accepts_numeric_storage_and_condition_order(case):
    _, registry, runtime, options = case
    observed_entry = deepcopy(registry[options["registry_key"]])
    observed_entry["symbolic"]["a"][0] = 2.0
    observed_entry["symbolic"]["upper"][0] = 1000.0
    runtime[options["runtime_key"]] = model_expression(observed_entry)
    assert compare(case).status == "failed"  # Explicit legacy strict convention.
    result = compare(case, comparison="representation_normalized")
    assert result.status == "passed"
    assert result.evidence["raw_structure_equal"] is False
    assert result.expected != result.observed
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("kind", [
    "value", "bounds", "endpoint", "fallback", "symbol_assumption", "expansion",
    "branch_order", "noncommutative_order", "decimal_approximation",
])
def test_normalized_comparison_retains_meaningful_expression_differences(case, kind):
    _, _, runtime, options = case
    temperature = sp.Symbol("T")
    expected = model_expression({"symbolic": {"a": [2], "upper": [1000]}})
    if kind in ("value", "bounds", "endpoint", "fallback"):
        condition = sp.And(temperature > 0, temperature < 1000)
        value, fallback = 2 * temperature, 0
        if kind == "value":
            value = sp.Float("2.000001") * temperature
        elif kind == "bounds":
            condition = sp.And(temperature > 0, temperature < 1001)
        elif kind == "endpoint":
            condition = sp.And(temperature >= 0, temperature < 1000)
        else:
            fallback = 1
        observed = sp.Piecewise((value, condition), (fallback, True))
    elif kind == "symbol_assumption":
        expected, observed = temperature, sp.Symbol("T", positive=True)
    elif kind == "expansion":
        expected = (temperature + 1)**2
        observed = sp.expand(expected)
    elif kind == "branch_order":
        branches = ((1, temperature < 100), (2, temperature < 200))
        expected = sp.Piecewise(*branches, (0, True), evaluate=False)
        observed = sp.Piecewise(*reversed(branches), (0, True), evaluate=False)
    elif kind == "noncommutative_order":
        left, right = sp.symbols("A B", commutative=False)
        expected, observed = left * right, right * left
    else:
        expected, observed = sp.Rational(1, 10), sp.Float("0.1")
    runtime[options["runtime_key"]] = observed
    result = compare(
        case, build_expected=lambda entry: expected,
        comparison="representation_normalized",
        relative_tolerance=0 if kind == "decimal_approximation" else 1e-8,
    )
    assert result.status == "failed"


@pytest.mark.parametrize("expected,observed,tolerance,matches", [
    (1, 1 + 5e-9, 1e-8, True), (1, 1 + 2e-8, 1e-8, False),
    (-1, -1 - 5e-9, 1e-8, True),
    (0, sp.Rational(1, 10**400), 1e-8, False),
    (sp.Rational(1, 10**400), 0, 1e-8, False),
    (7, 8, 0.125, True), (8, 7, 0.125, True), (7, 8, 0.124, False),
    (10**400, 10**400 + 10**391, 1e-8, True),
    (10**400, 10**400 + 10**393, 1e-8, False),
    (sp.Rational(1, 10), sp.Float("0.1"), 1e-8, True),
    (1, 1 + 5e-9, 0, False),
])
def test_normalized_numeric_tolerance_is_symmetric_relative_and_has_no_absolute_floor(
    case, expected, observed, tolerance, matches
):
    _, _, runtime, options = case
    runtime[options["runtime_key"]] = observed
    result = compare(
        case, build_expected=lambda entry: expected,
        comparison="representation_normalized", relative_tolerance=tolerance,
    )
    assert (result.status == "passed") is matches
    assert result.evidence["relative_tolerance"] == tolerance
    assert result.evidence["absolute_tolerance"] == 0
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("kind", ["condition", "exponent", "fallback"])
def test_tiny_changes_to_expression_structure_remain_exact(case, kind):
    _, _, runtime, options = case
    temperature = sp.Symbol("T")
    condition = temperature < 1000
    value, fallback = temperature**2, sp.Integer(5)
    expected = sp.Piecewise((value, condition), (fallback, True))
    if kind == "condition":
        condition = temperature < sp.Float("1000.000001")
    elif kind == "exponent":
        value = temperature**sp.Float("2.000000001")
    else:
        fallback = sp.Float("5.000000001")
    runtime[options["runtime_key"]] = sp.Piecewise((value, condition), (fallback, True))
    result = compare(
        case, build_expected=lambda entry: expected,
        comparison="representation_normalized",
    )
    assert result.status == "failed"


def test_close_commutative_terms_use_a_complete_matching_not_greedy_order(case):
    _, _, runtime, options = case
    temperature = sp.Symbol("T")
    def expression(coefficients):
        return sp.Add(*(sp.Mul(value, temperature, evaluate=False)
                        for value in coefficients), evaluate=False)
    expected = expression((sp.Integer(1), sp.Rational(102, 100)))
    observed = expression((sp.Rational(101, 100), sp.Rational(99, 100)))
    runtime[options["runtime_key"]] = observed
    result = compare(
        case, build_expected=lambda entry: expected,
        comparison="representation_normalized", relative_tolerance=0.02,
    )
    assert result.status == "passed"
    runtime[options["runtime_key"]] = expression((sp.Rational(99, 100),) * 2)
    assert compare(
        case, build_expected=lambda entry: expected,
        comparison="representation_normalized", relative_tolerance=0.02,
    ).status == "failed"


@pytest.mark.parametrize("tolerance", [-1, float("nan"), float("inf"), True, "1e-8"])
def test_invalid_relative_tolerances_are_rejected(case, tolerance):
    with pytest.raises(ValueError, match="relative_tolerance"):
        compare(case, relative_tolerance=tolerance)


def test_strict_runtime_comparisons_report_zero_effective_tolerance(case):
    _, _, runtime, options = case
    runtime[options["runtime_key"]] = 1 + 5e-9
    result = compare(case, build_expected=lambda entry: 1)
    assert result.status == "failed"
    assert result.evidence["relative_tolerance"] == 0


@pytest.mark.parametrize("kind", [
    "and_order", "relation_direction", "add_order", "mul_order", "numeric_precision",
])
def test_normalized_comparison_ignores_only_declared_representation_differences(
    case, kind
):
    _, _, runtime, options = case
    temperature = sp.Symbol("T")
    other = sp.Symbol("P")
    if kind == "and_order":
        expected = sp.Piecewise(
            (1, sp.And(temperature >= 0, temperature < 10000)), (0, True)
        )
        observed = sp.Piecewise(
            (1.0, sp.And(temperature < 10000.0, temperature >= 0.0)), (0.0, True)
        )
    elif kind == "relation_direction":
        expected = sp.Piecewise((1, sp.Ge(temperature, 0, evaluate=False)), (0, True))
        observed = sp.Piecewise(
            (1.0, sp.Le(0.0, temperature, evaluate=False)), (0, True)
        )
    elif kind == "add_order":
        expected = sp.Add(temperature, other, 1, evaluate=False)
        observed = sp.Add(1.0, other, temperature, evaluate=False)
    elif kind == "mul_order":
        expected = sp.Mul(temperature, other, 2, evaluate=False)
        observed = sp.Mul(2.0, other, temperature, evaluate=False)
    else:
        expected, observed = sp.Float("0.5", 20), sp.Float("0.5", 60)
    runtime[options["runtime_key"]] = observed
    result = compare(
        case, build_expected=lambda entry: expected,
        comparison="representation_normalized",
    )
    assert result.status == "passed"


@pytest.mark.parametrize("number", [0, 1, 1.25])
def test_finite_numeric_references_are_supported(case, number):
    _, _, runtime, options = case
    runtime[options["runtime_key"]] = se.sympify(number)
    assert compare(case, build_expected=lambda entry: number).status == "passed"


def test_plugin_and_consumer_tables_are_separate_checks(case):
    check, registry, plugin, options = case
    consumer = {options["runtime_key"]: sp.Integer(123)}
    consumer_check = AuditCheck("runtime.consumer", check.target)
    findings = [
        compare(case),
        compare_runtime_reference(
            consumer_check, registry, consumer,
            **(options | {"runtime_name": "synthetic.consumer.stable"}),
        ),
    ]
    report = audit_endmember_export([check, consumer_check], findings)
    assert report["summary"]["counts"]["passed"] == 1
    assert report["summary"]["counts"]["failed"] == 1
    assert findings[0].evidence["runtime_name"] != findings[1].evidence["runtime_name"]
    assert plugin[options["runtime_key"]] == model_expression(
        registry[options["registry_key"]]
    )


def test_compound_sublattice_order_and_nested_runtime_keys_are_preserved():
    targets = [EndmemberTarget("B2", row) for row in (
        (("AL",), ("NI",)), (("NI",), ("AL",)),
    )]
    keys = [(target.phase, target.constituent_array) for target in targets]
    runtime = {keys[0]: sp.Integer(1), keys[1]: sp.Integer(2)}
    checks = [AuditCheck("runtime.reference", target) for target in targets]
    findings = [compare_runtime_reference(
        check, {"compound": {"a": [1]}}, runtime,
        registry_key="compound", runtime_key=key, runtime_name="synthetic.compounds",
        build_expected=lambda entry: sp.Integer(entry["a"][0]),
        expectation_basis="synthetic constant per explicitly mapped endmember",
        comparison="symbolic_structure",
    ) for check, key in zip(checks, keys)]
    report = audit_endmember_export(checks, findings)
    assert report["summary"]["counts"]["passed"] == 1
    assert report["summary"]["counts"]["failed"] == 1
    assert findings[0].evidence["runtime_key"] != findings[1].evidence["runtime_key"]


@pytest.mark.parametrize("observed,status", [("T + 1", "passed"), ("1 + T", "failed")])
def test_exact_text_mode_has_no_implicit_algebra(case, observed, status):
    _, _, runtime, options = case
    runtime[options["runtime_key"]] = observed
    result = compare(
        case, build_expected=lambda entry: "T + 1", comparison="exact_text"
    )
    assert result.status == status
    assert result.expected == {"text": "T + 1"}
    assert result.observed == {"text": observed}


def test_exact_text_does_not_call_arbitrary_str_methods(case):
    class NotText:
        def __str__(self):
            pytest.fail("Do not stringify arbitrary runtime values.")
    _, _, runtime, options = case
    runtime[options["runtime_key"]] = NotText()
    assert compare(
        case, build_expected=lambda entry: "T + 1", comparison="exact_text"
    ).status == "unsupported"


@pytest.mark.parametrize("option,value", [
    ("registry_key", ""), ("runtime_key", ""), ("runtime_key", []),
    ("runtime_key", ()), ("runtime_key", ("FE", 1)),
    ("runtime_name", ""), ("expectation_basis", ""), ("comparison", "guess"),
])
def test_invalid_configuration_is_rejected(case, option, value):
    with pytest.raises(ValueError):
        compare(case, **{option: value})


def test_invalid_containers_and_noncallable_builder_are_rejected(case):
    check, registry, runtime, options = case
    with pytest.raises(TypeError, match="check"):
        compare_runtime_reference({}, registry, runtime, **options)
    with pytest.raises(TypeError, match="registry"):
        compare_runtime_reference(check, [], runtime, **options)
    with pytest.raises(TypeError, match="runtime_references"):
        compare_runtime_reference(check, registry, [], **options)
    with pytest.raises(TypeError, match="build_expected"):
        compare(case, build_expected="discover it")
    del options["comparison"]
    with pytest.raises(TypeError, match="comparison"):
        compare_runtime_reference(check, registry, runtime, **options)


@pytest.mark.parametrize("value", [
    {1: "bad key"}, {"bad": float("inf")}, {"bad": object()},
])
def test_source_must_be_a_strict_json_snapshot(case, value):
    _, registry, _, options = case
    registry[options["registry_key"]] = value
    with pytest.raises(ValueError, match="keys must be strings|finite JSON-compatible"):
        compare(case)


def test_existing_builder_and_debye_safeguard_with_isolated_inputs(case):
    from libreCalphad.models.energy import create_espei_custom_refstate_stable

    check, _, _, options = case
    source = {"offset": {"HM": [100, "fix"], "SM": [2, "fix"]}}
    registry = {"explicit": source}
    runtime = {"explicit-loaded": create_espei_custom_refstate_stable(source)}
    options |= {
        "registry_key": "explicit", "runtime_key": "explicit-loaded",
        "build_expected": create_espei_custom_refstate_stable,
        "expectation_basis": "existing LC builder; synthetic affine offsets only",
    }
    assert compare_runtime_reference(
        check, registry, runtime, **options
    ).status == "passed"
    registry["explicit"] = {"debye": {"theta": [300]}}
    result = compare_runtime_reference(check, registry, runtime, **options)
    assert result.status == "unsupported"
    assert result.code == "RUNTIME_BUILDER_UNSUPPORTED"


def test_import_and_text_checks_need_no_third_party_or_plugin_imports(tmp_path):
    repository = Path(__file__).resolve().parents[2]
    script = f"""
import sys
sys.path.insert(0, {str(repository)!r})
from libreCalphad.databases.endmember_audit import AuditCheck, EndmemberTarget
from libreCalphad.databases.endmember_runtime_audit import compare_runtime_reference
check = AuditCheck('runtime.reference', EndmemberTarget('B2', (('AL',), ('NI',))))
result = compare_runtime_reference(
    check, {{'source': {{'text': 'T'}}}}, {{('explicit', 'key'): 'T'}},
    registry_key='source', runtime_key=('explicit', 'key'),
    runtime_name='synthetic', build_expected=lambda entry: entry['text'],
    expectation_basis='explicit upstream text representation', comparison='exact_text',
)
assert result.status == 'passed'
assert not any(name in sys.modules for name in (
    'pycalphad', 'espei', 'numpy', 'refstate', 'sympy', 'symengine',
))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", script], cwd=tmp_path,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == []
