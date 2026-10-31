"""Native transfer checks use only synthetic, in-memory pycalphad databases."""

from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
from pycalphad import Database, variables as v
import symengine as se
import sympy as sp

from libreCalphad.databases.endmember_audit import (
    AuditCheck, EndmemberTarget, audit_endmember_export,
)
from libreCalphad.databases.endmember_native_audit import (
    compare_native_magnetic_p, compare_native_parameter, compare_native_phase_hint,
)


P_HINT = "ihj_magnetic_structure_factor"
AFM_HINT = "ihj_magnetic_afm_factor"


def window(value, lower=0, upper=10000):
    return se.Piecewise(
        (se.sympify(value), se.And(v.T >= lower, v.T < upper)), (0, True)
    )


@pytest.fixture(params=[
    ("BCC_A2", (("FE",), ("VA",)), (1, 1)),
    ("B2", (("AL",), ("NI",)), (2, 1)),
])
def case(request):
    phase, constituents, ratios = request.param
    db = Database()
    db.add_phase(phase, {P_HINT: 0.25, AFM_HINT: 0}, ratios)
    # Both choices occur on each sublattice so reversed configurations are valid
    # but distinct; no Fe-specific vacancy/site-ratio convention is inferred.
    names = [row[0] for row in constituents]
    db.elements.update(names)
    db.species.update(v.Species(name) for name in names)
    db.add_phase_constituents(phase, [names, names])
    models = {
        "einstein": {"theta": [300, "fit", 7]},
        "xiong": {
            "beta": [2, "fix"], "p": [0.25, "fit", 3],
            "Tc": [1000, "fix"], "Tn": [50, "fix"],
        },
        "two-state": {
            "expression": "a + b*T", "a": [10000, "fix"], "b": [5, "fit", 99],
            "symbols": ["WRONG"], "variable_values": [999, 888],
        },
    }
    values = {"THETA": math.log(300), "BMAGN": 2, "TC": 1000, "NT": 50,
              "GD": 10000 + 5 * v.T}
    for kind, value in values.items():
        db.add_parameter(kind, phase, constituents, 0, window(value))
    return EndmemberTarget(phase, constituents), models, db, ratios


def compare(case, kind="THETA", **kwargs):
    target, models, db, _ = case
    options = {
        "parameter_type": kind, "temperature_bounds": (0, 10000),
        "normalization_basis": "synthetic raw native parameters; no molar scaling",
        "parse_expression": sp.sympify,
    }
    options.update(kwargs)
    return compare_native_parameter(
        AuditCheck(f"native.{kind}", target), models, db, **options
    )


def matching_row(case, kind):
    target, _, db, _ = case
    return db.search(lambda row: row["phase_name"] == target.phase
                     and row["parameter_type"] == kind)[0]


@pytest.mark.parametrize("kind", ["THETA", "BMAGN", "TC", "NT", "GD"])
def test_named_native_transfer_and_strict_report(case, kind):
    target, models, db, ratios = case
    before = deepcopy((
        models, db._parameters.all(), db.phases[target.phase].model_hints
    ))
    result = compare(case, kind)
    assert result.status == "passed"
    assert result.code == "NATIVE_PARAMETER_MATCH"
    assert result.expected == result.observed
    assert result.evidence["site_ratios"] == list(ratios)
    assert result.evidence["scope"] == "direct_seed_records"
    assert result.evidence["normalization_basis"].startswith("synthetic raw")
    report = audit_endmember_export([result.check], [result])
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert (models, db._parameters.all(), db.phases[target.phase].model_hints) == before


def test_gd_uses_named_coefficients_not_optimizer_vectors(case):
    _, models, _, _ = case
    result = compare(case, "GD")
    assert result.evidence["gd_named_coefficients"] == {"a": 10000, "b": 5}
    models["two-state"]["b"][0] = 6
    changed = compare(case, "GD")
    assert changed.status == "failed"
    assert changed.code == "NATIVE_PARAMETER_MISMATCH"
    assert changed.evidence["gd_named_coefficients"]["b"] == 6
    assert "888" not in changed.expected["text"]


@pytest.mark.parametrize("kind", ["THETA", "BMAGN", "TC", "NT", "GD"])
def test_missing_records_fail(case, kind):
    target, _, db, _ = case
    db._parameters.remove(lambda row: row["parameter_type"] == kind)
    result = compare(case, kind)
    assert result.status == "failed"
    assert result.code == "NATIVE_PARAMETER_MISSING"
    assert result.evidence["candidate_count"] == 0
    assert result.check.target == target


@pytest.mark.parametrize("changed,code", [
    (False, "NATIVE_PARAMETER_DUPLICATE"), (True, "NATIVE_PARAMETER_CONFLICT"),
])
def test_duplicate_and_conflicting_records_are_never_summed_or_overwritten(
    case, changed, code
):
    target, _, db, _ = case
    value = window(99) if changed else matching_row(case, "THETA")["parameter"]
    db.add_parameter("THETA", target.phase, target.constituent_array, 0, value)
    before = deepcopy(db._parameters.all())
    result = compare(case)
    assert result.status == "failed"
    assert result.code == code
    assert result.evidence["candidate_count"] == 2
    assert len(result.observed) == 2
    assert db._parameters.all() == before


def test_unexpected_order_is_a_conflict_not_an_ignored_parameter(case):
    target, _, db, _ = case
    db.add_parameter("THETA", target.phase, target.constituent_array, 1, window(99))
    result = compare(case)
    assert result.status == "failed"
    assert result.code == "NATIVE_PARAMETER_ORDER_CONFLICT"
    assert result.evidence["candidate_orders"] == [0, 1]


@pytest.mark.parametrize("kind", ["TC", "NT"])
def test_tc_and_nt_can_coexist_but_explicit_forbidden_scope_is_checked(case, kind):
    assert compare(case, kind).status == "passed"
    forbidden = "NT" if kind == "TC" else "TC"
    result = compare(case, kind, forbidden_parameter_types=(forbidden,))
    assert result.status == "failed"
    assert result.code == "NATIVE_FORBIDDEN_PARAMETER_PRESENT"
    assert result.evidence["forbidden_types_found"] == [forbidden]
    _, _, db, _ = case
    db._parameters.remove(lambda row: row["parameter_type"] == forbidden)
    assert compare(
        case, kind, forbidden_parameter_types=(forbidden,)
    ).status == "passed"


def test_exact_configuration_ignores_other_endmembers_and_phases(case):
    target, _, db, _ = case
    reversed_array = tuple(reversed(target.constituent_array))
    db.add_parameter("THETA", target.phase, reversed_array, 0, window(99))
    db.add_parameter("NT", target.phase, reversed_array, 0, window(99))
    db.add_parameter("THETA", "UNRELATED", target.constituent_array, 0, window(99))
    result = compare(case)
    assert result.status == "passed"
    assert result.evidence["candidate_count"] == 1


@pytest.mark.parametrize("kind", ["value", "bounds", "endpoint"])
def test_value_and_branch_mask_mismatches_are_visible(case, kind):
    row = matching_row(case, "THETA")
    if kind == "value":
        expression = window(300)  # THETA is ln(theta), not theta.
    elif kind == "bounds":
        expression = window(math.log(300), upper=9000)
    else:
        expression = se.Piecewise(
            (math.log(300), se.And(v.T > 0, v.T < 10000)), (0, True)
        )
    _, _, db, _ = case
    db._parameters.update({"parameter": expression}, doc_ids=[row.doc_id])
    result = compare(case)
    assert result.status == "failed"
    assert result.code == "NATIVE_PARAMETER_MISMATCH"


@pytest.mark.parametrize("kind,value", [
    ("THETA", math.log(300)), ("BMAGN", 2.0), ("TC", 1000.0), ("NT", 50.0),
    ("GD", 10000.0 + 5.0 * v.T),
])
def test_equal_integer_float_values_and_condition_order_do_not_fail(case, kind, value):
    _, _, db, _ = case
    row = matching_row(case, kind)
    db._parameters.update(
        {"parameter": window(value, lower=0.0, upper=10000.0)}, doc_ids=[row.doc_id]
    )
    before = deepcopy(db._parameters.all())
    result = compare(case, kind)
    assert result.status == "passed"
    assert result.evidence["comparison"] == "representation_normalized"
    assert result.evidence["raw_structure_equal"] is False
    assert result.expected != result.observed  # Preserve original representations.
    assert db._parameters.all() == before
    assert compare(case, kind, comparison="symbolic_structure").status == "failed"


def test_one_float_step_passes_default_but_not_zero_tolerance(case):
    _, _, db, _ = case
    row = matching_row(case, "BMAGN")
    db._parameters.update(
        {"parameter": window(math.nextafter(2.0, math.inf))}, doc_ids=[row.doc_id]
    )
    result = compare(case, "BMAGN")
    assert result.status == "passed"
    assert result.evidence["relative_tolerance"] == 1e-8
    assert result.evidence["absolute_tolerance"] == 0
    assert compare(case, "BMAGN", relative_tolerance=0).status == "failed"
    strict = compare(case, "BMAGN", comparison="symbolic_structure")
    assert strict.status == "failed"
    assert strict.evidence["relative_tolerance"] == 0


@pytest.mark.parametrize("kind,coefficient", [
    ("THETA", 5.68205827952035),
    ("BMAGN", 2.57531051532679),
    ("TC", 1045.35253953725),
])
def test_xml_precision_rounding_passes_without_altering_parameters(
    case, kind, coefficient
):
    _, models, db, _ = case
    models["einstein"]["theta"][0] = 293.5530227028929
    models["xiong"]["beta"][0] = 2.5753105153267883
    models["xiong"]["Tc"][0] = 1045.352539537248
    row = matching_row(case, kind)
    db._parameters.update(
        {"parameter": window(coefficient, upper=10000.0)}, doc_ids=[row.doc_id]
    )
    before = deepcopy(db._parameters.all())
    assert compare(case, kind).status == "passed"
    assert compare(case, kind, relative_tolerance=0).status == "failed"
    assert db._parameters.all() == before


@pytest.mark.parametrize("changed,expected_status", [
    (2.0 * (1 + 5e-9), "passed"), (2.0 * (1 + 2e-8), "failed"),
])
def test_relative_tolerance_limits_native_value_changes(case, changed, expected_status):
    _, _, db, _ = case
    row = matching_row(case, "BMAGN")
    db._parameters.update({"parameter": window(changed)}, doc_ids=[row.doc_id])
    assert compare(case, "BMAGN").status == expected_status


def test_tolerance_does_not_relax_native_bounds(case):
    _, _, db, _ = case
    row = matching_row(case, "BMAGN")
    db._parameters.update(
        {"parameter": window(2, upper=10000.00001)}, doc_ids=[row.doc_id]
    )
    assert compare(case, "BMAGN").status == "failed"


def test_tolerance_never_approves_duplicate_native_records(case):
    target, _, db, _ = case
    db.add_parameter(
        "BMAGN", target.phase, target.constituent_array, 0, window(2.0 + 1e-9)
    )
    assert compare(case, "BMAGN").code == "NATIVE_PARAMETER_DUPLICATE"
    assert compare(case, "BMAGN", relative_tolerance=0).code == (
        "NATIVE_PARAMETER_CONFLICT"
    )


def test_duplicates_differing_only_in_representation_still_fail(case):
    target, _, db, _ = case
    db.add_parameter(
        "BMAGN", target.phase, target.constituent_array, 0,
        window(2.0, lower=0.0, upper=10000.0),
    )
    assert compare(case, "BMAGN").code == "NATIVE_PARAMETER_DUPLICATE"
    assert compare(case, "BMAGN", comparison="symbolic_structure").code == (
        "NATIVE_PARAMETER_CONFLICT"
    )


def test_database_symbols_are_not_silently_resolved(case):
    row = matching_row(case, "THETA")
    _, _, db, _ = case
    db.symbols["LTHETA"] = math.log(300)
    db._parameters.update(
        {"parameter": window(se.Symbol("LTHETA"))}, doc_ids=[row.doc_id]
    )
    assert compare(case).code == "NATIVE_PARAMETER_MISMATCH"


def test_missing_database_phase_and_invalid_target(case):
    target, models, db, _ = case
    options = {"parameter_type": "THETA", "temperature_bounds": (0, 10000),
               "normalization_basis": "synthetic raw parameters"}
    check = AuditCheck("native.THETA", target)
    assert compare_native_parameter(
        check, models, None, **options
    ).status == "not_checked"
    assert compare_native_parameter(
        check, models, Database(), **options
    ).code == "NATIVE_PHASE_MISSING"
    invalid = EndmemberTarget(target.phase, (("UNDECLARED",),))
    assert compare_native_parameter(
        AuditCheck("native.THETA", invalid), models, db, **options
    ).code == "NATIVE_TARGET_INVALID"


def test_missing_seed_does_not_invoke_a_gd_parser(case):
    target, models, _, _ = case
    def unexpected(text):
        pytest.fail("A parser must not run when no seed was supplied.")
    result = compare_native_parameter(
        AuditCheck("native.GD", target), models, None, parameter_type="GD",
        temperature_bounds=(0, 10000), normalization_basis="synthetic raw GD",
        parse_expression=unexpected,
    )
    assert result.status == "not_checked"


@pytest.mark.parametrize("mutation,code,status", [
    ("missing_model", "NATIVE_FITTED_MODEL_MISSING", "not_checked"),
    ("missing_coefficient", "NATIVE_FITTED_PARAMETER_MISSING", "not_checked"),
    ("invalid_model", "NATIVE_FITTED_MODEL_UNSUPPORTED", "unsupported"),
    ("invalid_coefficient", "NATIVE_FITTED_VALUE_UNSUPPORTED", "unsupported"),
])
def test_unavailable_fitted_expectations_never_pass(case, mutation, code, status):
    _, models, _, _ = case
    if mutation == "missing_model":
        del models["einstein"]
    elif mutation == "missing_coefficient":
        del models["einstein"]["theta"]
    elif mutation == "invalid_model":
        models["einstein"] = []
    else:
        models["einstein"]["theta"] = [True]
    result = compare(case)
    assert result.status == status
    assert result.code == code


@pytest.mark.parametrize("with_einstein", [True, False])
def test_debye_is_never_treated_as_native_einstein(case, with_einstein):
    _, models, _, _ = case
    models["debye"] = {"theta": [300]}
    if not with_einstein:
        del models["einstein"]
    assert compare(case).code == "NATIVE_DEBYE_UNSUPPORTED"


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_theta_cannot_be_logged_or_reported_as_a_pass(case, value):
    _, models, _, _ = case
    models["einstein"]["theta"] = [value]
    with pytest.raises(ValueError, match="positive|finite"):
        compare(case)


@pytest.mark.parametrize("mutation,code", [
    ("missing", "NATIVE_FITTED_PARAMETER_MISSING"),
    ("invalid", "NATIVE_FITTED_VALUE_UNSUPPORTED"),
    ("metadata", "NATIVE_GD_METADATA_UNSUPPORTED"),
])
def test_gd_missing_or_invalid_names_do_not_use_cached_values(case, mutation, code):
    _, models, _, _ = case
    if mutation == "missing":
        del models["two-state"]["b"]
    elif mutation == "invalid":
        models["two-state"]["b"] = []
    else:
        models["two-state"]["expression"] = "variable_values + T"
    result = compare(case, "GD")
    assert result.code == code
    assert result.status in ("unsupported", "not_checked")


def test_gd_parser_is_explicit_and_errors_are_not_swallowed(case):
    assert compare(case, "GD", parse_expression=None).status == "unsupported"
    assert compare(
        case, "GD", parse_expression=lambda text: text
    ).status == "unsupported"
    def unsupported(text):
        raise NotImplementedError("synthetic unsupported expression")
    assert compare(case, "GD", parse_expression=unsupported).status == "unsupported"
    def broken(text):
        raise KeyError("parser configuration")
    with pytest.raises(KeyError, match="parser configuration"):
        compare(case, "GD", parse_expression=broken)


def test_gd_preserves_temperature_and_pressure_as_independent_variables(case):
    _, models, db, _ = case
    models["two-state"]["expression"] = "a + b*T + c*P"
    models["two-state"]["c"] = [2]
    row = matching_row(case, "GD")
    db._parameters.update(
        {"parameter": window(10000 + 5 * v.T + 2 * v.P)}, doc_ids=[row.doc_id]
    )
    result = compare(case, "GD")
    assert result.status == "passed"
    assert result.evidence["gd_named_coefficients"] == {"a": 10000, "b": 5, "c": 2}


@pytest.mark.parametrize("mutation", ["missing", "invalid", "nonfinite"])
def test_fitted_p_cannot_be_replaced_by_missing_or_cached_values(case, mutation):
    target, models, db, _ = case
    if mutation == "missing":
        del models["xiong"]["p"]
    else:
        models["xiong"]["p"] = [] if mutation == "invalid" else [float("nan")]
    models["xiong"]["variable_values"] = [0.25]
    options = {"hint_name": P_HINT, "expectation_basis": "synthetic named p"}
    check = AuditCheck("native.p", target)
    if mutation == "nonfinite":
        with pytest.raises(ValueError, match="finite"):
            compare_native_magnetic_p(check, models, db, **options)
    else:
        result = compare_native_magnetic_p(check, models, db, **options)
        assert result.status == (
            "not_checked" if mutation == "missing" else "unsupported"
        )


def test_presence_of_native_checks_does_not_complete_a_pending_cp_scope(case):
    result = compare(case)
    cp_check = AuditCheck("thermodynamics.Cp", result.check.target)
    report = audit_endmember_export([result.check, cp_check], [result])
    assert report["summary"]["status"] == "incomplete"
    assert report["summary"]["counts"]["not_checked"] == 1


def test_compound_species_and_vacancy_labels_are_not_decomposed_or_normalized():
    db = Database()
    db.elements.update(("AL", "O", "VA"))
    db.species.update((v.Species("AL2O3", {"AL": 2, "O": 3}), v.Species("VA")))
    db.add_phase("COMPOUND", {}, (3, 2))
    db.add_phase_constituents("COMPOUND", [["AL2O3"], ["VA"]])
    target = EndmemberTarget("COMPOUND", (("AL2O3",), ("VA",)))
    db.add_parameter("THETA", target.phase, target.constituent_array, 0,
                     window(math.log(300)))
    result = compare_native_parameter(
        AuditCheck("native.THETA", target), {"einstein": {"theta": [300]}}, db,
        parameter_type="THETA", temperature_bounds=(0, 10000),
        normalization_basis="declared raw compound-species parameter; no scaling",
    )
    assert result.status == "passed"
    assert result.evidence["site_ratios"] == [3, 2]
    assert result.check.target.constituent_array == (("AL2O3",), ("VA",))


def test_unsupported_and_nonfinite_native_expressions(case):
    row = matching_row(case, "THETA")
    _, _, db, _ = case
    db._parameters.update({"parameter": "not parsed implicitly"}, doc_ids=[row.doc_id])
    assert compare(case).code == "NATIVE_EXPRESSION_UNSUPPORTED"
    db._parameters.update({"parameter": se.oo}, doc_ids=[row.doc_id])
    with pytest.raises(ValueError, match="nonfinite"):
        compare(case)


def test_fitted_p_and_activation_hints_are_separate_read_only_checks(case):
    target, models, db, _ = case
    before = deepcopy(db.phases[target.phase].model_hints)
    checks = [AuditCheck(name, target) for name in ("native.p", "native.activation")]
    p = compare_native_magnetic_p(
        checks[0], models, db, hint_name=P_HINT,
        expectation_basis="synthetic fitted p versus selected phase-wide hint",
    )
    activation = compare_native_phase_hint(
        checks[1], db, hint_name=AFM_HINT, expected=0,
        expectation_basis="declared Xiong activation; not installed-formula validation",
    )
    assert p.status == activation.status == "passed"
    assert p.model == "xiong" and p.parameter == "p"
    models["xiong"]["p"][0] = 0.331
    mismatch = compare_native_magnetic_p(
        checks[0], models, db, hint_name=P_HINT, expectation_basis="synthetic fitted p",
    )
    assert mismatch.code == "NATIVE_PHASE_HINT_MISMATCH"
    assert mismatch.expected == 0.331 and mismatch.observed == 0.25
    report = audit_endmember_export(checks, [mismatch, activation])
    assert report["summary"]["counts"]["failed"] == 1
    assert report["summary"]["counts"]["passed"] == 1
    assert db.phases[target.phase].model_hints == before


@pytest.mark.parametrize("mutation", ["missing", "wrong", "boolean"])
def test_missing_and_wrong_phase_hints_do_not_pass(case, mutation):
    target, _, db, _ = case
    hints = db.phases[target.phase].model_hints
    if mutation == "missing":
        del hints[AFM_HINT]
    else:
        hints[AFM_HINT] = 1 if mutation == "wrong" else False
    result = compare_native_phase_hint(
        AuditCheck("native.activation", target), db, hint_name=AFM_HINT,
        expected=0, expectation_basis="synthetic exact activation hint",
    )
    assert result.status == "failed"


def test_compound_order_is_preserved_in_combined_report():
    db = Database()
    db.elements.update(("AL", "NI"))
    db.species.update((v.Species("AL"), v.Species("NI")))
    db.add_phase("B2", {}, (2, 1))
    db.add_phase_constituents("B2", [["AL", "NI"], ["AL", "NI"]])
    targets = [EndmemberTarget("B2", row) for row in (
        (("AL",), ("NI",)), (("NI",), ("AL",)),
    )]
    for target, value in zip(targets, (math.log(300), 99)):
        db.add_parameter(
            "THETA", target.phase, target.constituent_array, 0, window(value)
        )
    checks = [AuditCheck("native.THETA", target) for target in targets]
    findings = [compare_native_parameter(
        check, {"einstein": {"theta": [300]}}, db, parameter_type="THETA",
        temperature_bounds=(0, 10000), normalization_basis="raw endmember parameters",
    ) for check in checks]
    report = audit_endmember_export(checks, findings)
    assert report["summary"]["counts"]["passed"] == 1
    assert report["summary"]["counts"]["failed"] == 1
    assert findings[0].check.target != findings[1].check.target


@pytest.mark.parametrize("option,value", [
    ("parameter_type", "G"), ("normalization_basis", ""),
    ("temperature_bounds", (1, 1)), ("temperature_bounds", (0, float("inf"))),
    ("temperature_bounds", (False, 100)), ("temperature_bounds", (0,)),
    ("forbidden_parameter_types", ("THETA",)),
    ("comparison", "guess"), ("comparison", "exact_text"),
    ("relative_tolerance", -1), ("relative_tolerance", float("nan")),
    ("relative_tolerance", float("inf")), ("relative_tolerance", True),
    ("relative_tolerance", "1e-8"), ("relative_tolerance", 10**400),
])
def test_invalid_configuration_is_rejected(case, option, value):
    with pytest.raises(ValueError):
        compare(case, **{option: value})


def test_invalid_input_types_and_missing_fit(case):
    target, models, db, _ = case
    check = AuditCheck("native.THETA", target)
    options = {"parameter_type": "THETA", "temperature_bounds": (0, 10000),
               "normalization_basis": "raw native parameters"}
    assert compare_native_parameter(check, None, db, **options).status == "not_checked"
    for bad_check, bad_models, bad_db in (
        ({}, models, db), (check, [], db), (check, models, {})
    ):
        with pytest.raises(TypeError):
            compare_native_parameter(bad_check, bad_models, bad_db, **options)
    with pytest.raises(TypeError, match="parse_expression"):
        compare(case, parse_expression="guess")
    with pytest.raises(TypeError, match="forbidden"):
        compare(case, forbidden_parameter_types=[])


def test_import_and_missing_seed_check_need_no_third_party_packages(tmp_path):
    repository = Path(__file__).resolve().parents[2]
    script = f"""
import sys
sys.path.insert(0, {str(repository)!r})
from libreCalphad.databases.endmember_audit import AuditCheck, EndmemberTarget
from libreCalphad.databases.endmember_native_audit import compare_native_parameter
check = AuditCheck('native.THETA', EndmemberTarget('B2', (('AL',), ('NI',))))
result = compare_native_parameter(
    check, {{'einstein': {{'theta': [300]}}}}, None,
    parameter_type='THETA', temperature_bounds=(0, 10000),
    normalization_basis='synthetic raw parameters',
)
assert result.status == 'not_checked'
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
