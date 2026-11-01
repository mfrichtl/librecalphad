"""Explicit-scope transfer works for unary and ordered compound endmembers."""

from dataclasses import replace
import json
import subprocess
import sys

import pytest
from pycalphad import Database, variables as v
import symengine as se

from libreCalphad.databases.endmember_audit import EndmemberTarget
from libreCalphad.databases.endmember_implementation import (
    EndmemberImplementationPlan, apply_endmember_implementation,
    inspect_endmember_symbol_impact, verify_implementation_roundtrip, _copy_database,
    preview_endmember_implementation,
)


@pytest.fixture(params=[("BCC_A2", (("FE",), ("VA",)), (1, 3)),
                        ("COMPOUND", (("AL",), ("NI",)), (2, 1))])
def transfer(request):
    phase, array, ratios = request.param
    seed = Database()
    seed.elements.update(["FE", "VA", "AL", "NI"])
    seed.species.update(v.Species(name) for name in seed.elements)
    seed.add_phase(phase, {}, ratios)
    seed.add_phase_constituents(phase, [["FE", "AL"], ["VA", "NI"]])
    seed.add_parameter("G", phase, array, 0, se.Symbol("REF"))
    seed.add_parameter("G", phase, [["FE"], ["NI"]], 0, 456)
    seed.add_parameter("L", phase, [["FE", "AL"], ["NI"]], 1, 123)
    seed.symbols.update(REF=100, UNUSED=200)
    generated = _copy_database(seed)
    generated.symbols["REF"] = 300
    registry = {"chosen": {"old": True}, "unrelated": {"keep": 1}}
    staged = {"chosen": {"new": True}, "unrelated": {"do_not_copy": 2}}
    plan = EndmemberImplementationPlan(
        target=EndmemberTarget(phase, array), site_ratios=ratios,
        parameter_types=("G",), absent_parameter_types=("GD",), symbols=("REF",),
        registry_keys=("chosen",), normalization_basis="explicit fixture basis",
        reference_convention="declared compound/unary convention", review_reason="test",
    )
    return seed, generated, registry, staged, plan


def apply(transfer, **kwargs):
    seed, generated, registry, staged, plan = transfer
    return apply_endmember_implementation(
        seed, generated, registry=registry, generated_registry=staged,
        plan=plan, **kwargs,
    )


def test_scoped_transfer_preserves_all_inputs_and_unrelated_content(transfer):
    seed, generated, registry, staged, plan = transfer
    original = _copy_database(seed)
    result, updated, evidence = apply(transfer)
    assert seed.symbols == original.symbols
    assert seed._parameters.all() == original._parameters.all()
    assert result is not seed and result.symbols["REF"] == 300
    assert result.symbols is not seed.symbols
    assert result.phases[plan.target.phase] is not seed.phases[plan.target.phase]
    assert result.refstates is not seed.refstates
    assert updated == {"chosen": {"new": True}, "unrelated": {"keep": 1}}
    assert registry["chosen"] == {"old": True}
    assert staged["unrelated"] == {"do_not_copy": 2}
    assert sorted(map(repr, result._parameters.all())) == sorted(
        map(repr, seed._parameters.all())
    )
    assert evidence["unselected_records_preserved"] is True
    assert evidence["assessment_status"] == "unapproved"
    json.dumps(evidence, allow_nan=False)
    again, _, _ = apply_endmember_implementation(
        result, generated, registry=updated, generated_registry=staged, plan=plan,
    )
    assert again._parameters.all() == result._parameters.all()
    assert again.symbols == result.symbols


def test_shared_transitive_symbol_consumers_need_acknowledgment(transfer):
    seed, _, _, _, plan = transfer
    seed.symbols["ALIAS"] = se.Symbol("REF") + 10
    seed.add_parameter("G", plan.target.phase, [["AL"], ["VA"]], 0, se.Symbol("ALIAS"))
    assert len(inspect_endmember_symbol_impact(
        seed, transfer[1], plan=plan,
    )["parameter_consumers"]) == 1
    with pytest.raises(ValueError, match="Shared symbols"):
        apply(transfer)
    result, _, evidence = apply(transfer, acknowledge_shared_symbols=True)
    impact = evidence["symbol_impact"]
    assert impact["transitive_symbols"] == ["ALIAS", "REF"]
    assert len(impact["parameter_consumers"]) == 1
    assert impact["parameter_consumers"][0]["thermodynamic_status"] == "not_checked"
    assert result.symbols["ALIAS"] == seed.symbols["ALIAS"]


@pytest.mark.parametrize("kind", ["duplicate", "order", "forbidden", "hints", "ratios",
                                  "missing_symbol", "missing_registry", "dependency"])
def test_ambiguous_or_undeclared_changes_are_refused(transfer, kind):
    seed, generated, _, staged, plan = transfer
    array = plan.target.constituent_array
    if kind == "duplicate":
        generated.add_parameter("G", plan.target.phase, array, 0, 99)
    elif kind == "order":
        seed.add_parameter("G", plan.target.phase, array, 1, 99)
    elif kind == "forbidden":
        seed.add_parameter("GD", plan.target.phase, array, 0, 99)
    elif kind == "hints":
        generated.phases[plan.target.phase].model_hints["activation"] = 1
    elif kind == "ratios":
        generated.phases[plan.target.phase].sublattices = (1, 9)
    elif kind == "missing_symbol":
        del generated.symbols["REF"]
    elif kind == "missing_registry":
        del staged["chosen"]
    else:
        generated.symbols["REF"] = se.Symbol("UNDECLARED")
        generated.symbols["UNDECLARED"] = 10
    with pytest.raises(ValueError):
        apply(transfer)


def test_ordered_sublattice_identity_is_not_collapsed(transfer):
    seed, generated, registry, staged, plan = transfer
    reversed_plan = replace(plan, target=EndmemberTarget(
        plan.target.phase, tuple(reversed(plan.target.constituent_array)),
    ))
    with pytest.raises(ValueError, match="Ordered target"):
        apply_endmember_implementation(
            seed, generated, registry=registry, generated_registry=staged,
            plan=reversed_plan,
        )


@pytest.mark.parametrize("field,value", [
    ("site_ratios", (1, float("inf"))), ("site_ratios", (True, 3)),
    ("parameter_types", ()), ("parameter_types", ("G", "G")),
    ("absent_parameter_types", ("G",)), ("registry_keys", ()),
    ("normalization_basis", ""), ("review_reason", ""),
])
def test_invalid_scopes_fail_before_application(transfer, field, value):
    with pytest.raises(ValueError):
        replace(transfer[-1], **{field: value})


def test_xml_roundtrip_checks_all_records_not_just_selected_target(transfer, tmp_path):
    result, _, _ = apply(transfer)
    # Load a canonical XML seed first so metadata uses the writer's numeric
    # representation. Production always starts from a caller-supplied file.
    path = tmp_path / "db.xml"
    result.to_file(path)
    canonical = Database(path)
    canonical.to_file(tmp_path / "roundtrip.xml")
    loaded = Database(tmp_path / "roundtrip.xml")
    evidence = verify_implementation_roundtrip(canonical, loaded)
    assert evidence["parameter_count"] == 3 and evidence["status"] == "passed"
    loaded.symbols["UNUSED"] = 999
    with pytest.raises(ValueError, match="symbols changed"):
        verify_implementation_roundtrip(canonical, loaded)


def test_new_implementation_modules_have_inert_imports():
    code = '''import sys
class NoScience:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy', 'scipy', 'espei', 'refstate',
                                     'matplotlib', 'sympy', 'symengine', 'pycalphad'):
            raise AssertionError('Unexpected scientific import: ' + fullname)
sys.meta_path.insert(0, NoScience())
import libreCalphad.databases.endmember_implementation
import libreCalphad.databases._implementation_report
import libreCalphad.fitting.unary_implementation
import libreCalphad.fitting.implementation_context
'''
    process = subprocess.run([sys.executable, "-B", "-c", code],
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stderr


@pytest.mark.parametrize("kind", ["nan", "infinity", "cycle", "unresolved"])
def test_nonfinite_and_unresolved_generated_expressions_are_refused(transfer, kind):
    generated = transfer[1]
    generated.symbols["REF"] = {
        "nan": se.nan, "infinity": se.oo,
        "cycle": se.Symbol("REF") + 1, "unresolved": se.Symbol("MISSING"),
    }[kind]
    with pytest.raises(ValueError):
        apply(transfer)


def test_roundtrip_tolerance_is_explicit_and_can_be_zero(transfer):
    result, _, _ = apply(transfer)
    changed = _copy_database(result)
    changed.symbols["UNUSED"] = se.RealDouble(200 + 1e-7)
    assert verify_implementation_roundtrip(result, changed)["relative_tolerance"] == (
        1e-8
    )
    with pytest.raises(ValueError, match="symbols changed"):
        verify_implementation_roundtrip(result, changed, relative_tolerance=0)
    with pytest.raises(ValueError, match="relative_tolerance"):
        verify_implementation_roundtrip(result, changed,
                                        relative_tolerance=float("inf"))


def test_native_generated_values_are_transferred_without_unary_scaling(transfer):
    seed, generated, registry, staged, plan = transfer
    generated.add_parameter("BMAGN", plan.target.phase,
                            plan.target.constituent_array, 0, 15)
    updated = replace(plan, parameter_types=("G", "BMAGN"))
    result, _, _ = apply_endmember_implementation(
        seed, generated, registry=registry, generated_registry=staged, plan=updated,
    )
    record = [r for r in result._parameters.all() if r["parameter_type"] == "BMAGN"]
    assert len(record) == 1 and float(record[0]["parameter"]) == 15
    assert all(r["parameter_type"] != "BMAGN" for r in seed._parameters.all())


def test_hypothetical_preview_is_not_shared_symbol_acknowledgment(transfer):
    seed, generated, registry, staged, plan = transfer
    seed.add_parameter("G", plan.target.phase, [["AL"], ["VA"]], 0, se.Symbol("REF"))
    _, _, evidence = preview_endmember_implementation(
        seed, generated, registry=registry, generated_registry=staged, plan=plan,
    )
    assert evidence["mode"] == "hypothetical_preview"
    assert evidence["acknowledge_shared_symbols"] is False
    assert evidence["shared_symbol_acknowledgment_required"] is True
    with pytest.raises(ValueError, match="Shared symbols"):
        apply(transfer)
