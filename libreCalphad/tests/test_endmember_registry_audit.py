"""Isolated transfer checks; no live fit, registry, plugin, or database inputs."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from libreCalphad.databases.endmember_audit import (
    AuditCheck,
    EndmemberTarget,
    audit_endmember_export,
)
from libreCalphad.databases.endmember_registry_audit import (
    compare_registry_alias,
    compare_registry_model,
    compare_registry_parameter,
)


@pytest.fixture(params=[
    ("BCC_A2", (("FE",), ("VA",)), "FE"),
    ("B2", (("AL",), ("NI",)), "explicit-compound-key"),
])
def case(request):
    phase, constituents, key = request.param
    target = EndmemberTarget(phase, constituents)
    fitted = {
        "einstein": {"theta": [300.0, [100, 500], "fit", 7]},
        "symbolic_LT": {
            "expression": "a*T + b*T**4", "temp_bounds": [0, 1811],
            "a": [0.006, "fit", 2], "b": [6.5e-13, "fix"],
            "variable_values": [999, 888],
        },
    }
    registry = {key: deepcopy(fitted), "UNRELATED": {"anything": 123}}
    registry[key]["einstein"]["theta"] = [300, "fix"]
    registry[key]["symbolic_LT"]["variable_values"] = [-1]
    registry[key]["Cp_fits.x"] = [888, 999]
    return target, key, fitted, registry


def parameter(case, *, fitted=None, registry=None, **kwargs):
    target, key, original_fit, original_registry = case
    options = {"registry_key": key, "model": "einstein", "parameter": "theta"}
    options.update(kwargs)
    return compare_registry_parameter(
        AuditCheck("registry.parameter", target),
        original_fit if fitted is None else fitted,
        original_registry if registry is None else registry,
        **options,
    )


def test_explicit_scope_and_round_trip(case):
    target, key, fitted, registry = case
    before = deepcopy((fitted, registry))
    checks = [AuditCheck(name, target) for name in (
        "registry.model.einstein", "registry.theta", "registry.symbolic.a",
        "registry.symbolic.expression", "registry.symbolic.bounds", "later.native",
    )]
    findings = [
        compare_registry_model(
            checks[0], fitted, registry, registry_key=key, model="einstein"
        ),
        compare_registry_parameter(
            checks[1], fitted, registry, registry_key=key,
            model="einstein", parameter="theta",
        ),
        compare_registry_parameter(
            checks[2], fitted, registry, registry_key=key,
            model="symbolic_LT", parameter="a",
        ),
        compare_registry_parameter(
            checks[3], fitted, registry, registry_key=key,
            model="symbolic_LT", parameter="expression", value_kind="literal",
        ),
        compare_registry_parameter(
            checks[4], fitted, registry, registry_key=key,
            model="symbolic_LT", parameter="temp_bounds", value_kind="literal",
        ),
    ]
    report = audit_endmember_export(checks, findings)
    assert report["summary"]["counts"]["passed"] == 5
    assert report["summary"]["status"] == "incomplete"
    assert report["findings"][-1]["code"] == "AUDIT_CHECK_NOT_RUN"
    assert all(row["target"] == target.to_dict() for row in report["findings"])
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert (fitted, registry) == before
    assert findings[1].expected == findings[1].observed == 300
    assert findings[1].evidence["registry_key"] == key


def test_exact_coefficient_mismatch_has_named_evidence(case):
    _, key, _, registry = case
    registry[key]["einstein"]["theta"][0] += 1e-10
    result = parameter(case)
    assert result.code == "REGISTRY_PARAMETER_MISMATCH"
    assert result.status == "failed"
    assert result.severity == "error"
    assert result.model == "einstein"
    assert result.parameter == "theta"
    assert result.expected == 300
    assert result.observed != 300
    assert result.evidence["comparison"] == "exact"


@pytest.mark.parametrize("value", [300, 300.0, [300], (300, "fix")])
def test_coefficient_scalar_and_record_forms(case, value):
    _, key, _, registry = case
    registry[key]["einstein"]["theta"] = value
    assert parameter(case).status == "passed"


@pytest.mark.parametrize("value", [None, [], True, "300", [False], {"value": 300}])
def test_invalid_stored_coefficient_is_not_a_match(case, value):
    _, key, _, registry = case
    registry[key]["einstein"]["theta"] = value
    result = parameter(case)
    assert result.code == "REGISTRY_PARAMETER_INVALID"
    assert result.status == "failed"
    assert result.expected == 300
    assert result.evidence["registry_parameter_present"] is True


@pytest.mark.parametrize("value", [None, [], True, "300", [False]])
def test_unsupported_fitted_coefficient_cannot_pass(case, value):
    _, _, fitted, _ = case
    fitted["einstein"]["theta"] = value
    result = parameter(case)
    assert result.code == "FITTED_PARAMETER_UNSUPPORTED"
    assert result.status == "unsupported"


@pytest.mark.parametrize("location", ["fitted", "stored"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_coefficients_require_explicit_handling(case, location, value):
    _, key, fitted, registry = case
    destination = fitted if location == "fitted" else registry[key]
    destination["einstein"]["theta"] = [value]
    with pytest.raises(ValueError, match="finite"):
        parameter(case)


@pytest.mark.parametrize("mutation,code,status", [
    ("entry_missing", "REGISTRY_ENTRY_MISSING", "failed"),
    ("model_missing", "REGISTRY_MODEL_MISSING", "failed"),
    ("parameter_missing", "REGISTRY_PARAMETER_MISSING", "failed"),
    ("fit_model_missing", "FITTED_MODEL_MISSING", "not_checked"),
    ("fit_parameter_missing", "FITTED_PARAMETER_MISSING", "not_checked"),
    ("entry_alias", "REGISTRY_MODEL_ENTRY_INVALID", "failed"),
    ("entry_null", "REGISTRY_MODEL_ENTRY_INVALID", "failed"),
    ("model_invalid", "REGISTRY_MODEL_INVALID", "failed"),
    ("fit_model_invalid", "FITTED_MODEL_UNSUPPORTED", "unsupported"),
])
def test_missing_and_malformed_inputs(case, mutation, code, status):
    _, key, fitted, registry = case
    if mutation == "entry_missing":
        del registry[key]
    elif mutation == "model_missing":
        del registry[key]["einstein"]
    elif mutation == "parameter_missing":
        del registry[key]["einstein"]["theta"]
    elif mutation == "fit_model_missing":
        del fitted["einstein"]
    elif mutation == "fit_parameter_missing":
        del fitted["einstein"]["theta"]
    elif mutation == "entry_alias":
        registry[key] = "GHSERFE"
    elif mutation == "entry_null":
        registry[key] = None
    elif mutation == "model_invalid":
        registry[key]["einstein"] = []
    else:
        fitted["einstein"] = []
    result = parameter(case)
    assert result.code == code
    assert result.status == status


def test_unavailable_inputs_differ_from_available_empty_inputs(case):
    target, key, fitted, registry = case
    check = AuditCheck("registry.model", target)
    options = {"registry_key": key, "model": "einstein"}
    for fit_input, registry_input in ((None, registry), (fitted, None), ({}, registry)):
        assert compare_registry_model(
            check, fit_input, registry_input, **options
        ).status == "not_checked"
    assert compare_registry_model(check, fitted, {}, **options).status == "failed"
    registry[key]["einstein"] = {}
    result = compare_registry_model(check, fitted, registry, **options)
    assert result.status == "passed"  # Presence does not certify contents.
    assert parameter(case).code == "REGISTRY_PARAMETER_MISSING"


def test_no_mapping_is_unsupported_and_no_unary_key_is_inferred(case):
    target, _, fitted, registry = case
    check = AuditCheck("registry.model", target)
    result = compare_registry_model(
        check, fitted, registry, registry_key=None, model="einstein"
    )
    assert result.code == "REGISTRY_MAPPING_UNSUPPORTED"
    report = audit_endmember_export([check], [result])
    assert report["summary"]["status"] == "incomplete"
    assert report["summary"]["complete"] is False
    # The same target may deliberately be mapped to any caller-selected key.
    registry["arbitrary"] = deepcopy(fitted)
    assert compare_registry_model(
        check, fitted, registry, registry_key="arbitrary", model="einstein"
    ).status == "passed"


@pytest.mark.parametrize("expected,observed,matches", [
    ("a*T", "T*a", False),  # Text transfer, not symbolic equivalence.
    ([0, 1811], [0, 1900], False),
    ([0, 1811], [0.0, 1811.0], True),
    ([0, 1], [False, True], False),
    ({"a": 1}, {"a": True}, False),
    ({"a": [1, None]}, {"a": [1.0, None]}, True),
    (None, None, True),
    ([1], [1, 2], False),
    ({"a": 1}, {"b": 1}, False),
])
def test_literal_comparisons_are_explicit_and_type_safe(
    case, expected, observed, matches
):
    _, key, fitted, registry = case
    fitted["symbolic_LT"]["expression"] = expected
    registry[key]["symbolic_LT"]["expression"] = observed
    result = parameter(
        case, model="symbolic_LT", parameter="expression", value_kind="literal"
    )
    assert (result.status == "passed") is matches
    assert result.expected == expected
    assert result.observed == observed
    assert result.evidence["value_kind"] == "literal"


@pytest.mark.parametrize("expected,observed,matches", [
    ([0, float("inf")], [0.0, float("inf")], True),
    ([-float("inf"), float("inf")], [-float("inf"), float("inf")], True),
    ([0, float("inf")], [0, 10000], False),
    ([0, float("inf")], [0, -float("inf")], False),
    ([0, float("inf")], [0, "Infinity"], False),
    ([0, float("inf")], [0, {"kind": "nonfinite", "value": "Infinity"}], False),
])
def test_infinite_temperature_bounds_compare_before_report_encoding(
    case, expected, observed, matches
):
    _, key, fitted, registry = case
    fitted["symbolic_LT"]["temp_bounds"] = expected
    registry[key]["symbolic_LT"]["temp_bounds"] = observed
    before = deepcopy((fitted, registry))
    result = parameter(
        case, model="symbolic_LT", parameter="temp_bounds", value_kind="literal"
    )
    assert (result.status == "passed") is matches
    assert result.expected[-1] == {"kind": "nonfinite", "value": "Infinity"}
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == result.to_dict()
    assert (fitted, registry) == before


@pytest.mark.parametrize("side", ["fitted", "stored"])
def test_nan_temperature_bounds_remain_invalid(case, side):
    _, key, fitted, registry = case
    destination = fitted if side == "fitted" else registry[key]
    destination["symbolic_LT"]["temp_bounds"] = [0, float("nan")]
    with pytest.raises(ValueError, match="finite"):
        parameter(
            case, model="symbolic_LT", parameter="temp_bounds", value_kind="literal"
        )


def test_missing_stored_bounds_report_the_infinite_expectation(case):
    _, key, fitted, registry = case
    fitted["symbolic_LT"]["temp_bounds"] = [0, float("inf")]
    del registry[key]["symbolic_LT"]["temp_bounds"]
    result = parameter(
        case, model="symbolic_LT", parameter="temp_bounds", value_kind="literal"
    )
    assert result.code == "REGISTRY_PARAMETER_MISSING"
    assert result.status == "failed"
    assert result.expected == [0, {"kind": "nonfinite", "value": "Infinity"}]
    json.dumps(result.to_dict(), allow_nan=False)


def test_model_with_infinite_bounds_in_alias_slot_is_a_reportable_mismatch(case):
    target, _, _, _ = case
    result = compare_registry_alias(
        AuditCheck("registry.alias", target),
        {"alias": {"symbolic": {"temp_bounds": [0, float("inf")]}}},
        registry_key="alias", expected_alias="GHSEREXAMPLE",
    )
    assert result.status == "failed"
    assert result.observed["symbolic"]["temp_bounds"][1] == {
        "kind": "nonfinite", "value": "Infinity",
    }
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("name", [
    "variable_values", "symbols", "Cp_fits.x", "Cp_fits.RSE",
    "HM_increment", "SM_increment",
])
def test_cached_metadata_is_not_a_named_coefficient(case, name):
    with pytest.raises(ValueError, match="named thermodynamic coefficient"):
        parameter(case, parameter=name)


@pytest.mark.parametrize("name", ["expression", "temp_bounds"])
def test_literal_fields_cannot_accidentally_compare_only_the_first_bound(case, name):
    with pytest.raises(ValueError, match="value_kind='literal'"):
        parameter(case, model="symbolic_LT", parameter=name)


def test_missing_fitted_parameter_is_not_a_failed_comparison(case):
    _, _, fitted, _ = case
    del fitted["einstein"]["theta"]
    assert parameter(case, registry={}).status == "not_checked"


def test_named_coefficient_mismatch_is_not_hidden_by_cached_values(case):
    _, key, fitted, registry = case
    registry[key]["symbolic_LT"]["variable_values"] = deepcopy(
        fitted["symbolic_LT"]["variable_values"]
    )
    registry[key]["symbolic_LT"]["a"][0] = 0.007
    result = parameter(case, model="symbolic_LT", parameter="a")
    assert result.status == "failed"
    assert result.expected == 0.006
    assert result.observed == 0.007


def test_alias_requires_explicit_key_and_expected_symbol(case):
    target, _, _, _ = case
    check = AuditCheck("registry.stable_alias", target)
    registry = {"caller-selected-alias": "GHSEREXAMPLE"}
    options = {
        "registry_key": "caller-selected-alias", "expected_alias": "GHSEREXAMPLE"
    }
    result = compare_registry_alias(check, registry, **options)
    assert result.code == "REGISTRY_ALIAS_MATCH"
    assert result.expected == result.observed == "GHSEREXAMPLE"
    assert compare_registry_alias(check, {}, **options).code == "REGISTRY_ENTRY_MISSING"
    assert compare_registry_alias(check, None, **options).status == "not_checked"
    options["registry_key"] = None
    assert compare_registry_alias(check, registry, **options).status == "unsupported"


@pytest.mark.parametrize("stored", ["GHSERWRONG", {"einstein": {}}, None, 123])
def test_alias_mismatch_including_accidental_model_copy(case, stored):
    target, _, _, _ = case
    result = compare_registry_alias(
        AuditCheck("registry.alias", target), {"alias": stored},
        registry_key="alias", expected_alias="GHSEREXAMPLE",
    )
    assert result.status == "failed"
    assert result.code == "REGISTRY_ALIAS_MISMATCH"
    assert result.expected == "GHSEREXAMPLE"
    assert result.observed == stored


def test_literals_and_alias_evidence_are_detached(case):
    target, key, fitted, registry = case
    result = parameter(
        case, model="symbolic_LT", parameter="temp_bounds", value_kind="literal"
    )
    registry[key]["symbolic_LT"]["temp_bounds"].append(999)
    fitted["symbolic_LT"]["temp_bounds"].append(888)
    assert result.expected == result.observed == [0, 1811]
    report = audit_endmember_export([result.check], [result])
    report["findings"][0]["expected"].append(777)
    assert result.expected == [0, 1811]
    assert result.check.target == target


@pytest.mark.parametrize("field,value,error", [
    ("registry_key", "", ValueError), ("model", "", ValueError),
    ("parameter", "", ValueError), ("value_kind", "automatic", ValueError),
])
def test_invalid_configuration_is_rejected(case, field, value, error):
    with pytest.raises(error):
        parameter(case, **{field: value})


def test_invalid_input_container_types(case):
    target, key, fitted, registry = case
    check = AuditCheck("registry.model", target)
    options = {"registry_key": key, "model": "einstein"}
    with pytest.raises(TypeError, match="check must be"):
        compare_registry_model({}, fitted, registry, **options)
    with pytest.raises(TypeError, match="fitted_models"):
        compare_registry_model(check, [], registry, **options)
    with pytest.raises(TypeError, match="registry must be"):
        compare_registry_model(check, fitted, [], **options)
    with pytest.raises(ValueError, match="expected_alias"):
        compare_registry_alias(check, registry, registry_key=key, expected_alias="")


@pytest.mark.parametrize("location", ["fitted", "stored"])
@pytest.mark.parametrize("kind", ["nonfinite", "object", "key", "cycle"])
def test_literal_payloads_must_be_strict_json(case, location, kind):
    _, key, fitted, registry = case
    if kind == "nonfinite":
        value = [float("nan")]
    elif kind == "object":
        value = object()
    elif kind == "key":
        value = {1: "not a JSON key"}
    else:
        value = []
        value.append(value)
    destination = fitted if location == "fitted" else registry[key]
    destination["symbolic_LT"]["temp_bounds"] = value
    with pytest.raises(ValueError, match="JSON-compatible|keys must be strings"):
        parameter(
            case, model="symbolic_LT", parameter="temp_bounds", value_kind="literal"
        )


def test_ordered_compound_targets_remain_distinct_in_one_report():
    targets = [EndmemberTarget("B2", row) for row in (
        (("AL",), ("NI",)), (("NI",), ("AL",)),
    )]
    checks = [AuditCheck("registry.theta", target) for target in targets]
    fitted = {"einstein": {"theta": [300]}}
    registry = {
        "forward": deepcopy(fitted),
        "reverse": {"einstein": {"theta": [400]}},
    }
    findings = [compare_registry_parameter(
        check, fitted, registry, registry_key=key, model="einstein", parameter="theta"
    ) for check, key in zip(checks, ("forward", "reverse"))]
    report = audit_endmember_export(checks, findings)
    assert report["summary"]["counts"]["passed"] == 1
    assert report["summary"]["counts"]["failed"] == 1
    assert report["findings"][0]["target"] != report["findings"][1]["target"]


def test_adapter_import_and_use_have_no_third_party_or_file_dependencies(tmp_path):
    repository = Path(__file__).resolve().parents[2]
    script = f"""
import sys
sys.path.insert(0, {str(repository)!r})
from libreCalphad.databases.endmember_audit import AuditCheck, EndmemberTarget
from libreCalphad.databases.endmember_registry_audit import compare_registry_parameter
check = AuditCheck('registry.a', EndmemberTarget('B2', (('AL',), ('NI',))))
result = compare_registry_parameter(
    check, {{'example': {{'a': [1, 'fit']}}}},
    {{'explicit': {{'example': {{'a': [1, 'fix']}}}}}},
    registry_key='explicit', model='example', parameter='a',
)
assert result.status == 'passed'
assert not any(name in sys.modules for name in ('pycalphad', 'espei', 'numpy'))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", script], cwd=tmp_path,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == []
