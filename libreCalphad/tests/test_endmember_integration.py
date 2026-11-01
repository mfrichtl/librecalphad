"""Read-only integration contracts, three-way conflicts, and review freshness."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
from pycalphad import Database, variables as v
import symengine as se

from libreCalphad.databases.endmember_audit import EndmemberTarget
from libreCalphad.databases.endmember_implementation import (
    EndmemberImplementationPlan, _copy_database,
)
from libreCalphad.databases.endmember_integration import (
    EndmemberChangeSet, apply_endmember_integration, build_endmember_change_set,
    plan_endmember_integration,
)
from libreCalphad.databases.endmember_integration_io import (
    apply_endmember_integration_files, load_endmember_change_set,
)


def set_parameter(dbf, phase, array, value, kind="G", order=0):
    ids = [r.doc_id for r in dbf._parameters.all()
           if r["phase_name"] == phase and
           [[s.name for s in row] for row in r["constituent_array"]] == array and
           r["parameter_type"] == kind]
    dbf._parameters.remove(doc_ids=ids)
    dbf.add_parameter(kind, phase, array, order, value)


@pytest.fixture(params=[("BCC", [["FE"], ["VA"]], [1, 3]),
                         ("COMPOUND", [["AL"], ["NI"]], [2, 1])])
def case(request):
    phase, array, ratios = request.param
    baseline = Database()
    baseline.elements.update(["FE", "VA", "AL", "NI"])
    baseline.species.update(v.Species(name) for name in baseline.elements)
    baseline.add_phase(phase, {}, ratios)
    baseline.add_phase_constituents(phase, [["FE", "AL"], ["VA", "NI"]])
    baseline.add_parameter("G", phase, array, 0, se.Symbol("REF"))
    baseline.add_parameter("L", phase, [["FE", "AL"], ["NI"]], 1, 123)
    baseline.add_phase("OTHER", {}, [1])
    baseline.add_phase_constituents("OTHER", [["FE", "NI"]])
    baseline.add_parameter("G", "OTHER", [["FE"]], 0, 900)
    baseline.symbols.update(REF=100, UNUSED=200)
    baseline.refstates["FE"] = {"phase": phase, "mass": 50., "H298": 0., "S298": 0.}
    proposed = _copy_database(baseline)
    proposed.symbols["REF"] = 300
    set_parameter(proposed, phase, array, se.Symbol("REF") + 5)
    registry = {"chosen": {"A": [1., "fix"]}, "unrelated": {"keep": 1}}
    updated = {**deepcopy(registry), "chosen": {"A": [2., "fix"]}}
    plan = EndmemberImplementationPlan(
        target=EndmemberTarget(phase, array), site_ratios=ratios,
        parameter_types=("G",), absent_parameter_types=("GD",), symbols=("REF",),
        registry_keys=("chosen",), normalization_basis="declared per mole atoms",
        reference_convention="explicit fixture convention", review_reason="unit test",
    )
    return baseline, proposed, registry, updated, plan


def build(case, **kwargs):
    baseline, proposed, registry, updated, plan = case
    return build_endmember_change_set(
        baseline, proposed, plan=plan, baseline_registry=registry,
        proposed_registry=updated, source_id="fixture-stage-001",
        source_mode="hypothetical_preview", **kwargs,
    )


def plan_current(case, changes=None, current=None, registry=None):
    return plan_endmember_integration(
        changes or build(case), current if current is not None else case[0],
        current_registry=registry if registry is not None else case[2],
    )


def test_ready_detached_serializable_and_never_accepts_or_mutates(case):
    baseline, proposed, registry, updated, _ = case
    originals = (_copy_database(baseline), _copy_database(proposed),
                 deepcopy(registry), deepcopy(updated))
    findings = [{"status": "failed", "message": "Known Cp discrepancy"}]
    changes = build(case, review_findings=findings, limitations=["not converged"])
    findings[0]["message"] = "edited"
    result = plan_current(case, changes)
    assert result["status"] == "ready"
    assert {e["status"] for e in result["entries"]} == {"ready"}
    assert result["assessment_status"] == "unapproved"
    assert result["application_status"] == "not_performed"
    assert result["review_freshness"]["status"] == "unchanged"
    assert result["review_findings"][0]["message"] == "Known Cp discrepancy"
    assert result["source"]["mode"] == "hypothetical_preview"
    assert result["source"]["integrity"] == "not_checked_supplied_objects"
    assert "not converged" in result["source_limitations"]
    detached = changes.to_dict()
    detached["operations"].clear()
    assert len(changes.to_dict()["operations"]) == 3
    with pytest.raises(FrozenInstanceError):
        changes._snapshot = "{}"
    restored = EndmemberChangeSet.from_dict(changes.to_dict())
    assert restored.to_dict() == changes.to_dict()
    json.dumps(result, allow_nan=False)
    for actual, original in zip((baseline, proposed), originals[:2]):
        assert actual.symbols == original.symbols
        assert actual._parameters.all() == original._parameters.all()
        assert actual.phases[case[4].target.phase].__dict__ == (
            original.phases[case[4].target.phase].__dict__
        )
    assert registry == originals[2] and updated == originals[3]


@pytest.mark.parametrize("resource", ["symbol", "parameter", "registry"])
def test_overlapping_edit_is_a_conflict_and_stale(case, resource):
    current, registry = _copy_database(case[0]), deepcopy(case[2])
    if resource == "symbol":
        current.symbols["REF"] = 301
    elif resource == "parameter":
        set_parameter(current, case[4].target.phase,
                      case[4].target.to_dict()["constituent_array"], 999)
    else:
        registry["chosen"] = {"third_party": True}
    result = plan_current(case, current=current, registry=registry)
    assert result["status"] == "conflict"
    assert result["review_freshness"]["status"] == "stale"
    assert next(e for e in result["entries"] if e["identity"]["kind"] == resource)[
        "status"
    ] == "conflict"


def test_unrelated_edits_are_not_conflicts_or_silently_copied(case):
    current, registry = _copy_database(case[0]), deepcopy(case[2])
    current.symbols["UNUSED"] = 999
    set_parameter(current, "OTHER", [["FE"]], 901)
    registry["unrelated"] = {"keep": 5}
    result = plan_current(case, current=current, registry=registry)
    assert result["status"] == "ready"
    assert result["review_freshness"]["status"] == "unchanged"
    assert registry["unrelated"] == {"keep": 5}
    assert current.symbols["UNUSED"] == 999


def test_already_applied_and_partially_applied_do_not_create_false_conflicts(case):
    changes = build(case)
    result = plan_current(case, changes, current=case[1], registry=case[3])
    assert result["status"] == "already_applied"
    assert result["review_freshness"]["status"] == "unchanged"
    current = _copy_database(case[0])
    current.symbols["REF"] = 300
    result = plan_current(case, changes, current=current)
    assert result["status"] == "ready"
    assert {e["status"] for e in result["entries"]} == {"already_applied", "ready"}
    assert result["review_freshness"]["status"] == "unchanged"


def test_noop_scope_is_distinct_from_already_applied(case):
    baseline, _, registry, _, scope = case
    unchanged = (baseline, _copy_database(baseline),
                 registry, deepcopy(registry), scope)
    result = plan_current(unchanged)
    assert result["status"] == "no_changes"
    assert {e["status"] for e in result["entries"]} == {"unchanged"}


def test_changed_explicit_comparator_is_stale_but_not_a_transfer_conflict(case):
    changes = build(case, review_phases=["OTHER"], review_registry_keys=["unrelated"])
    current = _copy_database(case[0])
    set_parameter(current, "OTHER", [["FE"]], 901)
    result = plan_current(case, changes, current=current)
    assert result["status"] == "ready"
    assert result["review_freshness"]["status"] == "stale"
    registry = deepcopy(case[2])
    registry["unrelated"] = {"different": True}
    assert plan_current(case, changes, registry=registry)["review_freshness"][
        "status"
    ] == "stale"


def test_new_shared_consumer_and_alias_invalidate_previous_review(case):
    current = _copy_database(case[0])
    current.symbols["ALIAS"] = se.Symbol("REF") + 1
    set_parameter(current, "OTHER", [["FE"]], se.Symbol("ALIAS"))
    result = plan_current(case, current=current)
    assert result["status"] == "ready"
    assert result["shared_symbol_inventory_changed"] is True
    assert result["review_freshness"]["status"] == "stale"
    assert result["symbol_impact"]["transitive_symbols"] == ["ALIAS", "REF"]
    consumer = result["symbol_impact"]["parameter_consumers"][0]
    assert consumer["record"]["phase"] == "OTHER"
    assert consumer["thermodynamic_status"] == "not_checked"


def test_shared_consumer_native_change_invalidates_context_without_record_overlap(case):
    for dbf in case[:2]:
        set_parameter(dbf, "OTHER", [["FE"]], se.Symbol("REF"))
        dbf.add_parameter("THETA", "OTHER", [["FE"]], 0, 100)
    changes = build(case)
    current = _copy_database(case[0])
    set_parameter(current, "OTHER", [["FE"]], 101, kind="THETA")
    result = plan_current(case, changes, current=current)
    assert result["status"] == "ready"
    assert result["shared_symbol_inventory_changed"] is False
    assert result["review_freshness"]["status"] == "stale"


@pytest.mark.parametrize("kind", ["phase", "SER", "forbidden", "duplicate", "order"])
def test_guard_and_record_conflicts(case, kind):
    current = _copy_database(case[0])
    scope = case[4]
    array = scope.target.to_dict()["constituent_array"]
    if kind == "phase":
        current.phases[scope.target.phase].model_hints["changed"] = True
    elif kind == "SER":
        current.refstates["FE"]["H298"] = 10
    elif kind == "forbidden":
        current.add_parameter("GD", scope.target.phase, array, 0, 10)
    elif kind == "duplicate":
        current.add_parameter("G", scope.target.phase, array, 0, 10)
    else:
        set_parameter(current, scope.target.phase, array, 10, order=1)
    result = plan_current(case, current=current)
    assert result["status"] == "conflict"
    assert result["review_freshness"]["status"] == "stale"


def test_unselected_symbol_dependency_is_guarded_even_when_scope_already_applied(case):
    for dbf in case[:2]:
        dbf.symbols["HELPER"] = 5
    case[1].symbols["REF"] = 300 + se.Symbol("HELPER")
    changes = build(case)
    current = _copy_database(case[1])
    current.symbols["HELPER"] = 6
    result = plan_current(case, changes, current=current, registry=case[3])
    assert result["status"] == "conflict"
    assert any(g["name"] == "dependency:HELPER" and g["status"] == "conflict"
               for g in result["guards"])


def test_normalized_storage_is_equal_but_tiny_numeric_edit_is_not(case):
    current = _copy_database(case[0])
    current.symbols["REF"] = se.RealDouble(100.)
    assert plan_current(case, current=current)["status"] == "ready"
    current.symbols["REF"] = se.RealDouble(100. + 1e-10)
    assert plan_current(case, current=current)["status"] == "conflict"


@pytest.mark.parametrize("kind", ["unrelated_record", "unrelated_symbol", "registry",
                                  "phase", "missing_symbol", "dependency", "cycle",
                                  "nan", "infinite_value", "duplicate", "forbidden"])
def test_invalid_full_proposals_are_rejected(case, kind):
    proposed, scope = case[1], case[4]
    if kind == "unrelated_record":
        set_parameter(proposed, "OTHER", [["FE"]], 999)
    elif kind == "unrelated_symbol":
        proposed.symbols["UNUSED"] = 999
    elif kind == "registry":
        case[3]["unrelated"] = {"changed": True}
    elif kind == "phase":
        proposed.phases[scope.target.phase].sublattices = (9, 1)
    elif kind == "missing_symbol":
        del proposed.symbols["REF"]
    elif kind == "dependency":
        proposed.symbols["REF"] = se.Symbol("MISSING")
    elif kind == "cycle":
        proposed.symbols["REF"] = se.Symbol("REF")
    elif kind == "nan":
        proposed.symbols["REF"] = se.nan
    elif kind == "infinite_value":
        proposed.symbols["REF"] = se.oo
    else:
        proposed.add_parameter("G" if kind == "duplicate" else "GD", scope.target.phase,
                               scope.target.constituent_array, 0, 10)
    with pytest.raises(ValueError):
        build(case)


def test_missing_versus_null_registry_values_and_new_symbol_record(case):
    case[2].pop("chosen")
    case[3]["chosen"] = None
    del case[0].symbols["REF"]
    scope = case[4]
    array = scope.target.to_dict()["constituent_array"]
    ids = [r.doc_id for r in case[0]._parameters.all()
           if r["phase_name"] == scope.target.phase and r["parameter_type"] == "G"]
    case[0]._parameters.remove(doc_ids=ids)
    result = plan_current(case)
    assert result["status"] == "ready"
    registry_entry = next(e for e in result["entries"]
                          if e["identity"]["kind"] == "registry")
    assert registry_entry["baseline"] == {"present": False}
    assert registry_entry["proposed"]["present"] is True
    assert registry_entry["proposed"]["value"]["value"] is None


def test_numeric_infinite_bounds_are_evidence_not_reinterpreted_tags(case):
    case[2]["chosen"]["temp_bounds"] = [0, float("inf")]
    case[3]["chosen"]["temp_bounds"] = [0, float("inf")]
    changes = build(case)
    json.dumps(changes.to_dict(), allow_nan=False)
    current_registry = deepcopy(case[2])
    current_registry["chosen"]["temp_bounds"][1] = {
        "kind": "nonfinite", "value": "Infinity",
    }
    result = plan_current(case, changes, registry=current_registry)
    assert result["status"] == "conflict"


@pytest.mark.parametrize("kind", ["coefficient", "nan_bound"])
def test_registry_nonfinite_values_outside_valid_bound_endpoints_are_refused(
    case, kind
):
    if kind == "coefficient":
        case[3]["chosen"]["A"][0] = float("inf")
    else:
        case[3]["chosen"]["temp_bounds"] = [0, float("nan")]
    with pytest.raises(ValueError):
        build(case)


def test_snapshot_tampering_is_rejected_without_parsing_expression_strings(case):
    snapshot = build(case).to_dict()
    snapshot["operations"][0]["proposed"][0]["expression"]["text"] = "tampered"
    with pytest.raises(ValueError, match="integrity"):
        EndmemberChangeSet.from_dict(snapshot)
    snapshot = build(case).to_dict()
    snapshot["assessment_status"] = "accepted"
    with pytest.raises(ValueError, match="status"):
        EndmemberChangeSet.from_dict(snapshot)


def test_imports_do_not_load_science_or_plugins():
    code = '''import sys
class NoScience:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy','scipy','espei','refstate','matplotlib',
                                     'sympy','symengine','pycalphad'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoScience())
import libreCalphad.databases.endmember_integration
import libreCalphad.databases.endmember_integration_io
'''
    process = subprocess.run([sys.executable, "-B", "-c", code],
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stderr


def write_bundle(case, root, mode="hypothetical_preview"):
    root.mkdir()
    (root / "inputs").mkdir()
    baseline, proposed, registry, updated, scope = case
    database = "preview.xml" if mode == "hypothetical_preview" else "database.xml"
    registry_name = ("registry-preview.json" if mode == "hypothetical_preview"
                     else "LCRefstates.json")
    baseline.to_file(root / "inputs/full-seed.xml")
    proposed.to_file(root / database)
    (root / "inputs/LCRefstates.json").write_text(json.dumps(registry))
    (root / registry_name).write_text(json.dumps(updated))
    (root / "plan.json").write_text(json.dumps(scope.to_dict()))
    evidence = {"plan": scope.to_dict(), "mode": mode,
                "assessment_status": "unapproved", "output_database": database,
                "output_registry": registry_name, "candidate_outcome": "not_converged",
                "source_not_checked": ["reference convention"], "input_hashes": {
                    name: hashlib.sha256(
                        (root / "inputs" / name).read_bytes(),
                    ).hexdigest()
                    for name in ("full-seed.xml", "LCRefstates.json")
                }}
    (root / "implementation.json").write_text(json.dumps(evidence))
    (root / "report.html").write_text("<html>fixture report</html>")
    rehash(root, mode)
    return root


def rehash(root, mode="hypothetical_preview"):
    files = {p.relative_to(root).as_posix(): {
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()
    } for p in root.rglob("*") if p.is_file() and p.name != "manifest.json"}
    (root / "manifest.json").write_text(json.dumps({
        "completion_status": "complete", "assessment_status": "unapproved",
        "mode": mode, "files": files,
    }))


@pytest.mark.parametrize("mode", ["hypothetical_preview", "implementation_review"])
def test_bundle_loader_hash_verifies_all_artifacts_and_retains_source_status(
    case, tmp_path, mode
):
    root = write_bundle(case, tmp_path / "review", mode)
    before = {p.relative_to(root).as_posix(): p.read_bytes()
              for p in root.rglob("*") if p.is_file()}
    changes = load_endmember_change_set(root, trusted_inputs=True,
                                        review_phases=["OTHER"])
    data = changes.to_dict()
    assert data["source"]["integrity"] == "hash_verified_bundle"
    assert data["source"]["mode"] == mode
    assert data["assessment_status"] == "unapproved"
    inherited = data["review_findings"][0]["evidence"]
    assert inherited["candidate_outcome"] == "not_converged"
    assert "reference convention" in data["limitations"]
    current = Database(root / "inputs/full-seed.xml")
    assert plan_current(case, changes, current=current)["status"] == "ready"
    assert before == {p.relative_to(root).as_posix(): p.read_bytes()
                      for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("kind", ["incomplete", "tamper", "unlisted", "traversal",
                                  "symlink", "mode", "plan", "baseline_roles",
                                  "outputs", "duplicate_json", "nonfinite_json"])
def test_invalid_or_tampered_bundles_are_refused(case, tmp_path, kind):
    root = write_bundle(case, tmp_path / "review")
    if kind == "incomplete":
        (root / ".incomplete").touch()
    elif kind == "tamper":
        (root / "report.html").write_text("changed after completion")
    elif kind == "unlisted":
        (root / "extra.txt").write_text("unlisted")
    elif kind == "symlink":
        (root / "report.html").unlink()
        (tmp_path / "outside").write_text("<html>fixture report</html>")
        (root / "report.html").symlink_to(tmp_path / "outside")
    elif kind == "traversal":
        manifest = json.loads((root / "manifest.json").read_text())
        manifest["files"]["../outside"] = {"sha256": "0" * 64}
        (root / "manifest.json").write_text(json.dumps(manifest))
    elif kind == "mode":
        rehash(root, "accepted")
    elif kind == "duplicate_json":
        (root / "plan.json").write_text('{"target":1,"target":2}')
        rehash(root)
    elif kind == "nonfinite_json":
        (root / "plan.json").write_text('{"target":NaN}')
        rehash(root)
    else:
        evidence = json.loads((root / "implementation.json").read_text())
        if kind == "plan":
            evidence["plan"]["review_reason"] = "not the plan artifact"
        elif kind == "baseline_roles":
            evidence["input_hashes"]["full-seed.xml"] = "0" * 64
        else:
            evidence["output_registry"] = "../elsewhere"
        (root / "implementation.json").write_text(json.dumps(evidence))
        rehash(root)
    with pytest.raises(ValueError):
        load_endmember_change_set(root, trusted_inputs=True)


def test_bundle_change_during_load_is_refused(case, tmp_path, monkeypatch):
    from libreCalphad.databases import endmember_integration_io as module

    root = write_bundle(case, tmp_path / "review")
    original = module.build_endmember_change_set

    def edit(*args, **kwargs):
        result = original(*args, **kwargs)
        (root / "report.html").write_text("changed during read")
        rehash(root)
        return result

    monkeypatch.setattr(module, "build_endmember_change_set", edit)
    with pytest.raises(RuntimeError, match="changed"):
        load_endmember_change_set(root, trusted_inputs=True)


def test_missing_current_records_symbols_and_registry_are_explicit_conflicts(case):
    changes = build(case)
    current = _copy_database(case[0])
    ids = [r.doc_id for r in current._parameters.all()
           if r["phase_name"] == case[4].target.phase and r["parameter_type"] == "G"]
    current._parameters.remove(doc_ids=ids)
    del current.symbols["REF"]
    registry = {"unrelated": case[2]["unrelated"]}
    result = plan_current(case, changes, current=current, registry=registry)
    assert result["status"] == "conflict"
    assert {e["status"] for e in result["entries"]} == {"conflict"}


def test_removed_shared_consumer_is_stale(case):
    for dbf in case[:2]:
        set_parameter(dbf, "OTHER", [["FE"]], se.Symbol("REF"))
    changes = build(case)
    current = _copy_database(case[0])
    set_parameter(current, "OTHER", [["FE"]], 900)
    result = plan_current(case, changes, current=current)
    assert result["status"] == "ready"
    assert result["shared_symbol_inventory_changed"] is True
    assert result["review_freshness"]["status"] == "stale"


def test_changed_alias_and_unresolved_comparator_dependencies_are_stale(case):
    for dbf in case[:2]:
        dbf.symbols["ALIAS"] = se.Symbol("REF") + 1
        set_parameter(dbf, "OTHER", [["FE"]], se.Symbol("ALIAS"))
    changes = build(case)
    current = _copy_database(case[0])
    current.symbols["ALIAS"] = se.Symbol("REF") + 2
    result = plan_current(case, changes, current=current)
    assert result["status"] == "ready"
    assert result["review_freshness"]["status"] == "stale"
    del current.symbols["ALIAS"]
    result = plan_current(case, changes, current=current)
    assert any("dependencies_unavailable" in reason
               for reason in result["review_freshness"]["reasons"])


def test_snapshot_survives_later_edits_to_supplied_objects(case):
    changes = build(case)
    original = changes.to_dict()
    case[1].symbols["REF"] = 400
    case[3]["chosen"]["A"][0] = 5
    assert changes.to_dict() == original
    result = plan_current(case, changes)
    assert result["status"] == "ready"


def test_expression_strings_are_refused_not_evaluated(case):
    case[1].symbols["REF"] = "__import__('this_is_not_a_module')"
    with pytest.raises(ValueError, match="Unsupported expression"):
        build(case)


def test_branch_condition_edit_is_a_conflict(case):
    for dbf in case[:2]:
        dbf.symbols["REF"] = se.Piecewise((100, v.T < 1000), (200, True))
    case[1].symbols["REF"] = se.Piecewise((300, v.T < 1000), (400, True))
    changes = build(case)
    current = _copy_database(case[0])
    current.symbols["REF"] = se.Piecewise((100, v.T <= 1000), (200, True))
    assert plan_current(case, changes, current=current)["status"] == "conflict"


@pytest.mark.parametrize("value", [False, None, "yes", 1])
def test_bundle_loader_requires_trust_before_reading(value, tmp_path):
    with pytest.raises(ValueError, match="trusted"):
        load_endmember_change_set(tmp_path / "does-not-exist", trusted_inputs=value)


def test_bundle_loader_accepts_numeric_infinite_bounds_without_decoding_tags(
    case, tmp_path
):
    for registry in case[2:4]:
        registry["chosen"]["temp_bounds"] = [float("-inf"), float("inf")]
    root = write_bundle(case, tmp_path / "review")
    changes = load_endmember_change_set(root, trusted_inputs=True)
    data = changes.to_dict()
    json.dumps(data, allow_nan=False)
    entry = next(o for o in data["operations"] if o["identity"]["kind"] == "registry")
    assert entry["baseline"]["value"]["value"]["temp_bounds"] == [
        {"kind": "nonfinite", "value": "-Infinity"},
        {"kind": "nonfinite", "value": "Infinity"},
    ]


def test_optional_source_diagnostics_remain_evidence_not_acceptance(case, tmp_path):
    root = write_bundle(case, tmp_path / "review")
    candidate = {"outcome": "not_converged", "optimizer": {
        "performed": True, "success": False, "message": "Maximum iterations",
    }}
    context = {"coverage": {"status": "partial"}, "by_source": [],
               "limitations": ["unverified reference"], "observations": []}
    (root / "inputs/candidate.json").write_text(json.dumps(candidate))
    (root / "context-review.json").write_text(json.dumps(context))
    rehash(root)
    changes = load_endmember_change_set(root, trusted_inputs=True)
    findings = changes.to_dict()["review_findings"]
    saved = next(f for f in findings if f.get("artifact") == "inputs/candidate.json")
    assert saved["evidence"]["optimizer"]["success"] is False
    assert next(f for f in findings if f["kind"] == "source_context")[
        "evidence"
    ]["coverage"]["status"] == "partial"
    assert changes.to_dict()["assessment_status"] == "unapproved"


@pytest.mark.parametrize("field,value", [
    ("review_phases", ["missing"]), ("review_registry_keys", ["missing"]),
    ("review_phases", "OTHER"), ("limitations", [float("nan")]),
    ("review_findings", [{"value": float("inf")}]),
])
def test_invalid_review_scopes_and_nonfinite_evidence_are_refused(case, field, value):
    with pytest.raises((ValueError, TypeError)):
        build(case, **{field: value})


def test_contract_and_planner_wrong_types_are_actionable(case):
    with pytest.raises(TypeError, match="change_set"):
        plan_endmember_integration({}, case[0], current_registry=case[2])
    with pytest.raises(ValueError, match="schema"):
        EndmemberChangeSet.from_dict({})


def test_new_integration_guide_covers_api_freshness_and_nonpromotion():
    root = Path(__file__).resolve().parents[2]
    text = (root / "docs/endmember-integration.md").read_text()
    for term in ("build_endmember_change_set", "load_endmember_change_set",
                 "plan_endmember_integration", "already_applied", "review_phases",
                 "review_registry_keys", "trusted_inputs", "zero", "not_performed",
                 "source_xml_relative_tolerance", "XML_serialization_normalization"):
        assert term in text


@pytest.fixture
def application(case):
    changes = build_endmember_change_set(
        case[0], case[1], plan=case[4], baseline_registry=case[2],
        proposed_registry=case[3], source_id="reviewed-fixture",
        source_mode="implementation_review", review_findings=[{
            "kind": "source_implementation", "evidence": {
                "candidate_outcome": "not_converged", "known_Cp_error": 0.5,
            },
        }], limitations=["unresolved reference convention"],
    )
    return case, changes


def apply_case(application, current=None, registry=None, **overrides):
    case, changes = application
    current = case[0] if current is None else current
    registry = case[2] if registry is None else registry
    planning = plan_endmember_integration(changes, current, current_registry=registry)
    options = {
        "current_registry": registry, "proposed_registry": case[3],
        "authorized_change_set_sha256": changes.to_dict()["sha256"],
        "expected_current_sha256": planning["current_sha256"],
        "application_reason": "Explicit isolated scoped transfer, not acceptance",
        "acknowledge_nonconverged": True,
    }
    options.update(overrides)
    return apply_endmember_integration(changes, current, case[1], **options)


def test_application_reuses_review_and_preserves_unrelated_work(
    application, monkeypatch
):
    import pycalphad

    def no_science(*args, **kwargs):
        raise AssertionError("Scoped application must not repeat scientific review")

    monkeypatch.setattr(pycalphad, "calculate", no_science)
    monkeypatch.setattr(pycalphad, "Model", no_science)
    case, changes = application
    current, registry = _copy_database(case[0]), deepcopy(case[2])
    current.symbols["UNUSED"] = 999
    set_parameter(current, "OTHER", [["FE"]], 901)
    registry["unrelated"] = {"keep": 5}
    original = _copy_database(current)
    result, updated, evidence = apply_case(application, current, registry)
    assert result is not current and result.phases is not current.phases
    assert result.symbols["REF"] == 300 and result.symbols["UNUSED"] == 999
    assert result._parameters.all() != current._parameters.all()
    other = next(r for r in result._parameters.all() if r["phase_name"] == "OTHER")
    assert other["parameter"] == 901
    assert updated == {"chosen": case[3]["chosen"], "unrelated": {"keep": 5}}
    assert current._parameters.all() == original._parameters.all()
    assert current.symbols == original.symbols
    assert registry["chosen"] == case[2]["chosen"]
    assert evidence["application_status"] == "applied_to_detached_copy"
    assert evidence["assessment_status"] == "unapproved"
    assert evidence["installation_status"] == "not_performed"
    assert evidence["review_reuse"]["status"] == "reused_supplied_evidence"
    assert evidence["review_reuse"]["scientific_recalculation_performed"] is False
    assert evidence["planning"]["review_findings"] == (
        changes.to_dict()["review_findings"]
    )
    json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize("kind", ["authorization", "current_hash", "source", "conflict",
                                  "stale", "nonconverged", "reason", "boolean"])
def test_application_refuses_invalid_authorization_or_changed_context(
    application, kind
):
    case, changes = application
    current = _copy_database(case[0])
    options = {}
    if kind == "authorization":
        options["authorized_change_set_sha256"] = "0" * 64
    elif kind == "current_hash":
        options["expected_current_sha256"] = "0" * 64
    elif kind == "source":
        case[1].symbols["REF"] = 301
    elif kind == "conflict":
        current.symbols["REF"] = 101
    elif kind == "stale":
        # A new consumer creates stale review context without record overlap.
        set_parameter(current, "OTHER", [["FE"]], se.Symbol("REF"))
    elif kind == "nonconverged":
        options["acknowledge_nonconverged"] = False
    elif kind == "reason":
        options["application_reason"] = ""
    else:
        options["acknowledge_shared_symbols"] = 1
    original = _copy_database(current)
    with pytest.raises(ValueError):
        apply_case(application, current, **options)
    assert current.symbols == original.symbols
    assert current._parameters.all() == original._parameters.all()


def test_already_and_partially_applied_are_idempotent(application):
    case, _ = application
    partial = _copy_database(case[0])
    partial.symbols["REF"] = 300
    result, registry, first = apply_case(application, partial)
    again, updated, second = apply_case(application, result, registry)
    assert first["planning"]["status"] == "ready"
    assert second["planning"]["status"] == "already_applied"
    assert result._parameters.all() == again._parameters.all()
    assert result.symbols == again.symbols and registry == updated


def test_source_preview_stays_preview_and_cannot_acknowledge_shared_effects(case):
    changes = build(case)
    result, _, evidence = apply_case((case, changes))
    assert result.symbols["REF"] == 300
    assert evidence["mode"] == "hypothetical_preview"
    assert evidence["source"]["mode"] == "hypothetical_preview"
    assert evidence["review_reuse"]["status"] == "not_checked_no_findings"
    with pytest.raises(ValueError, match="preview"):
        apply_case((case, changes), acknowledge_shared_symbols=True)


def test_nonpreview_shared_effects_require_fresh_acknowledgment(case):
    for dbf in case[:2]:
        set_parameter(dbf, "OTHER", [["FE"]], se.Symbol("REF"))
    changes = build_endmember_change_set(
        case[0], case[1], plan=case[4], baseline_registry=case[2],
        proposed_registry=case[3], source_id="shared-fixture",
        source_mode="implementation_review",
    )
    with pytest.raises(ValueError, match="Shared-symbol"):
        apply_case((case, changes))
    _, _, evidence = apply_case((case, changes), acknowledge_shared_symbols=True)
    assert evidence["shared_symbol_acknowledgment_required"] is True
    assert evidence["acknowledge_shared_symbols"] is True
    assert evidence["assessment_status"] == "unapproved"


def test_declared_source_comparators_must_be_in_freshness_scope(case):
    findings = [{"kind": "source_context", "evidence": {"configuration": {
        "endmembers": {"other": {"target": {"phase": "OTHER"}}},
    }}}]
    changes = build(case, review_findings=findings)
    with pytest.raises(ValueError, match="review_phases.*OTHER"):
        apply_case((case, changes))
    covered = build(case, review_findings=findings, review_phases=["OTHER"])
    assert apply_case((case, covered))[2]["scoped_postcondition"] == "passed"


def test_changed_inputs_or_bad_transfer_cannot_escape_postconditions(
    application, monkeypatch
):
    from libreCalphad.databases import endmember_implementation as module

    original = module.apply_endmember_implementation

    def bad_transfer(*args, **kwargs):
        result, registry, evidence = original(*args, **kwargs)
        result.symbols["UNUSED"] = 777
        return result, registry, evidence

    monkeypatch.setattr(module, "apply_endmember_implementation", bad_transfer)
    with pytest.raises(RuntimeError, match="authorized scoped"):
        apply_case(application)


@pytest.mark.parametrize("which", ["current", "proposed"])
def test_concurrent_object_edits_are_detected_without_discarding_them(
    application, monkeypatch, which
):
    from libreCalphad.databases import endmember_implementation as module

    original = module.apply_endmember_implementation

    def edit(*args, **kwargs):
        result = original(*args, **kwargs)
        args[0 if which == "current" else 1].symbols["UNUSED"] = 777
        return result

    monkeypatch.setattr(module, "apply_endmember_implementation", edit)
    with pytest.raises(RuntimeError, match="input changed"):
        apply_case(application)
    case = application[0]
    assert case[0 if which == "current" else 1].symbols["UNUSED"] == 777


@pytest.fixture
def file_application(case, tmp_path):
    source = write_bundle(case, tmp_path / "source", "implementation_review")
    changes = load_endmember_change_set(source, trusted_inputs=True)
    current = Database(source / "inputs/full-seed.xml")
    current.symbols["UNUSED"] = 999
    set_parameter(current, "OTHER", [["FE"]], 901)
    current.to_file(tmp_path / "current.xml")
    registry = deepcopy(case[2])
    registry["unrelated"] = {"keep": 5}
    (tmp_path / "registry.json").write_text(json.dumps(registry))
    options = {
        "source_bundle": source, "current_database": tmp_path / "current.xml",
        "current_registry_file": tmp_path / "registry.json",
        "output_directory": tmp_path / "applied",
        "authorized_change_set_sha256": changes.to_dict()["sha256"],
        "expected_database_sha256": hashlib.sha256(
            (tmp_path / "current.xml").read_bytes(),
        ).hexdigest(),
        "expected_registry_sha256": hashlib.sha256(
            (tmp_path / "registry.json").read_bytes(),
        ).hexdigest(),
        "application_reason": "Apply reviewed fixture without rerunning science",
        "trusted_inputs": True, "acknowledge_nonconverged": True,
    }
    return changes, options


def test_file_application_writes_only_coordinated_copies_and_receipt(file_application):
    changes, options = file_application
    source = options["source_bundle"]
    protected = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    protected.update({p: p.read_bytes() for p in (
        options["current_database"], options["current_registry_file"],
    )})
    evidence = apply_endmember_integration_files(changes, **options)
    output = options["output_directory"]
    result = Database(output / "database.xml")
    registry = json.loads((output / "LCRefstates.json").read_text())
    assert float(result.symbols["REF"]) == 300
    assert float(result.symbols["UNUSED"]) == 999
    assert registry["chosen"] == {"A": [2., "fix"]}
    assert registry["unrelated"] == {"keep": 5}
    assert evidence["XML_preservation"]["status"] == "passed"
    assert evidence["XML_preservation"]["relative_tolerance"] == 1e-8
    assert evidence["registry_preservation"] == "passed"
    assert not (output / "report.html").exists()
    assert not (output / "generation").exists()
    assert not (output / ".incomplete").exists()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["completion_status"] == "complete"
    assert manifest["assessment_status"] == "unapproved"
    assert manifest["installation_status"] == "not_performed"
    for name, item in manifest["files"].items():
        actual = hashlib.sha256((output / name).read_bytes()).hexdigest()
        assert actual == item["sha256"]
    assert protected == {p: p.read_bytes() for p in protected}


@pytest.mark.parametrize("kind", ["trust", "authorization", "database_hash",
                                  "registry_hash", "existing", "inside_source",
                                  "source_tamper", "source_rehashed", "nonconvergence",
                                  "stale", "conflict"])
def test_file_preconditions_fail_without_claiming_an_output(file_application, kind):
    changes, original_options = file_application
    options = dict(original_options)
    if kind == "trust":
        options["trusted_inputs"] = False
    elif kind == "authorization":
        options["authorized_change_set_sha256"] = "0" * 64
    elif kind in ("database_hash", "registry_hash"):
        options["expected_" + kind.replace("_hash", "_sha256")] = "0" * 64
    elif kind == "existing":
        options["output_directory"].mkdir()
        (options["output_directory"] / "keep").write_text("existing")
    elif kind == "inside_source":
        options["output_directory"] = options["source_bundle"] / "new-output"
    elif kind in ("source_tamper", "source_rehashed"):
        (options["source_bundle"] / "report.html").write_text("different evidence")
        if kind == "source_rehashed":
            rehash(options["source_bundle"], "implementation_review")
    elif kind == "stale":
        changes = load_endmember_change_set(
            options["source_bundle"], trusted_inputs=True, review_phases=["OTHER"],
        )
        options["authorized_change_set_sha256"] = changes.to_dict()["sha256"]
    elif kind == "conflict":
        dbf = Database(options["current_database"])
        dbf.symbols["REF"] = 101
        dbf.to_file(options["current_database"], if_exists="overwrite")
        options["expected_database_sha256"] = hashlib.sha256(
            options["current_database"].read_bytes(),
        ).hexdigest()
    else:
        options["acknowledge_nonconverged"] = False
    with pytest.raises(ValueError):
        apply_endmember_integration_files(changes, **options)
    if kind == "existing":
        assert (options["output_directory"] / "keep").read_text() == "existing"
        assert list(options["output_directory"].iterdir()) == [
            options["output_directory"] / "keep",
        ]
    else:
        assert not options["output_directory"].exists()


@pytest.mark.parametrize("kind", ["write", "XML", "registry", "current_edit",
                                  "source_edit"])
def test_file_failures_keep_incomplete_evidence(file_application, monkeypatch, kind):
    from libreCalphad import atomic_io

    changes, options = file_application
    write_xml, write_json = atomic_io.write_xml_atomic, atomic_io.write_json_atomic

    def xml(path, result):
        if kind == "write":
            raise OSError("simulated disk failure")
        write_xml(path, result)
        if kind == "XML":
            modified = Database(path)
            modified.symbols["UNUSED"] = 777
            write_xml(path, modified)
        elif kind == "current_edit":
            path = options["current_database"]
            path.write_bytes(path.read_bytes() + b" ")
        elif kind == "source_edit":
            (options["source_bundle"] / "report.html").write_text("concurrent edit")
            rehash(options["source_bundle"], "implementation_review")

    def registry(path, value, **kwargs):
        if kind == "registry" and path.name == "LCRefstates.json":
            value = deepcopy(value)
            value["unrelated"] = {"corrupted": True}
        write_json(path, value, **kwargs)

    monkeypatch.setattr(atomic_io, "write_xml_atomic", xml)
    monkeypatch.setattr(atomic_io, "write_json_atomic", registry)
    with pytest.raises((OSError, ValueError, RuntimeError)):
        apply_endmember_integration_files(changes, **options)
    output = options["output_directory"]
    assert (output / ".incomplete").exists()
    assert not (output / "manifest.json").exists()
    assert (output / "application.json").exists()
    assert (output / "change-set.json").exists()


@pytest.mark.parametrize("infinite_bounds", [False, True])
def test_preview_file_application_preserves_mode_and_numeric_bounds(
    case, tmp_path, infinite_bounds
):
    if infinite_bounds:
        for registry in case[2:4]:
            registry["chosen"]["temp_bounds"] = [0, float("inf")]
    source = write_bundle(case, tmp_path / "source")
    changes = load_endmember_change_set(source, trusted_inputs=True)
    database = source / "inputs/full-seed.xml"
    registry_file = source / "inputs/LCRefstates.json"
    output = tmp_path / "preview-application"
    evidence = apply_endmember_integration_files(
        changes, source_bundle=source, current_database=database,
        current_registry_file=registry_file, output_directory=output,
        authorized_change_set_sha256=changes.to_dict()["sha256"],
        expected_database_sha256=hashlib.sha256(database.read_bytes()).hexdigest(),
        expected_registry_sha256=hashlib.sha256(registry_file.read_bytes()).hexdigest(),
        application_reason="Explicit hypothetical transfer, no promotion",
        trusted_inputs=True, acknowledge_nonconverged=True, xml_relative_tolerance=0,
    )
    assert evidence["mode"] == "hypothetical_preview"
    assert evidence["source"]["mode"] == "hypothetical_preview"
    assert evidence["acknowledge_shared_symbols"] is False
    assert evidence["XML_preservation"]["relative_tolerance"] == 0
    assert (output / "preview.xml").exists()
    assert (output / "registry-preview.json").exists()
    assert not (output / "database.xml").exists()
    assert not (output / "LCRefstates.json").exists()
    if infinite_bounds:
        registry = json.loads((output / "registry-preview.json").read_bytes())
        assert math.isinf(registry["chosen"]["temp_bounds"][1])
        json.dumps(changes.to_dict(), allow_nan=False)
        json.dumps(evidence, allow_nan=False)


def serialization_bundle(case, tmp_path, delta=1e-10):
    for dbf in case[:2]:
        set_parameter(dbf, "OTHER", [["FE"]], se.Symbol("UNUSED"))
    root = write_bundle(case, tmp_path / "source")
    serialized = Database(root / "preview.xml")
    serialized.symbols["UNUSED"] = se.RealDouble(200 + delta)
    serialized.to_file(root / "preview.xml", if_exists="overwrite")
    evidence = json.loads((root / "implementation.json").read_bytes())
    evidence["full_database_XML_preservation"] = {
        "status": "passed", "comparison": "representation_normalized",
        "relative_tolerance": 1e-8, "absolute_tolerance": 0,
    }
    (root / "implementation.json").write_text(json.dumps(evidence))
    rehash(root)
    return root


def test_explicit_source_serialization_normalization_preserves_destination_exactly(
    case, tmp_path
):
    root = serialization_bundle(case, tmp_path)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="outside the declared scope"):
        load_endmember_change_set(root, trusted_inputs=True)
    changes = load_endmember_change_set(
        root, trusted_inputs=True, review_phases=["OTHER"],
        source_xml_relative_tolerance=1e-8,
    )
    normalization = changes.to_dict()["source"]["XML_serialization_normalization"]
    assert set(normalization["normalized_symbols"]) == {"UNUSED"}
    assert normalization["relative_tolerance"] == 1e-8
    assert changes.to_dict()["comparison"]["relative_tolerance"] == 0
    current = Database(root / "inputs/full-seed.xml")
    assert plan_current(case, changes, current=current)["review_freshness"][
        "status"
    ] == "unchanged"
    current.symbols["UNUSED"] = se.RealDouble(200 + 5e-11)
    assert plan_current(case, changes, current=current)["review_freshness"][
        "status"
    ] == "stale"
    current.symbols["REF"] = se.RealDouble(100 + 5e-11)
    assert plan_current(case, changes, current=current)["status"] == "conflict"
    output = tmp_path / "applied"
    database = root / "inputs/full-seed.xml"
    registry_file = root / "inputs/LCRefstates.json"
    receipt = apply_endmember_integration_files(
        changes, source_bundle=root, current_database=database,
        current_registry_file=registry_file, output_directory=output,
        authorized_change_set_sha256=changes.to_dict()["sha256"],
        expected_database_sha256=hashlib.sha256(database.read_bytes()).hexdigest(),
        expected_registry_sha256=hashlib.sha256(registry_file.read_bytes()).hexdigest(),
        application_reason="Keep original unselected values despite source rounding",
        trusted_inputs=True, acknowledge_nonconverged=True,
    )
    applied = Database(output / "preview.xml")
    assert float(applied.symbols["UNUSED"]) == 200
    assert receipt["source"]["XML_serialization_normalization"] == normalization
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("kind", ["large_edit", "condition", "missing_proof",
                                  "exceeds_proof", "registry"])
def test_source_serialization_normalization_cannot_hide_structural_or_registry_edits(
    case, tmp_path, kind
):
    root = serialization_bundle(case, tmp_path,
                                delta=10 if kind == "large_edit" else 1e-10)
    tolerance = 1e-8
    if kind == "condition":
        original = Database(root / "inputs/full-seed.xml")
        original.symbols["UNUSED"] = se.Piecewise(
            (200, se.And(v.T >= 0, v.T < 1000)), (0, True),
        )
        original.to_file(root / "inputs/full-seed.xml", if_exists="overwrite")
        serialized = Database(root / "preview.xml")
        serialized.symbols["UNUSED"] = se.Piecewise(
            (200, se.And(v.T >= 0, v.T < 1000.000001)), (0, True),
        )
        serialized.to_file(root / "preview.xml", if_exists="overwrite")
        evidence = json.loads((root / "implementation.json").read_bytes())
        evidence["input_hashes"]["full-seed.xml"] = hashlib.sha256(
            (root / "inputs/full-seed.xml").read_bytes(),
        ).hexdigest()
        (root / "implementation.json").write_text(json.dumps(evidence))
    elif kind == "missing_proof":
        evidence = json.loads((root / "implementation.json").read_bytes())
        del evidence["full_database_XML_preservation"]
        (root / "implementation.json").write_text(json.dumps(evidence))
    elif kind == "exceeds_proof":
        tolerance = 1e-7
    elif kind == "registry":
        registry = json.loads((root / "registry-preview.json").read_bytes())
        registry["unrelated"] = {"changed": True}
        (root / "registry-preview.json").write_text(json.dumps(registry))
    rehash(root)
    with pytest.raises(ValueError):
        load_endmember_change_set(root, trusted_inputs=True,
                                  source_xml_relative_tolerance=tolerance)
