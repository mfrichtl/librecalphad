"""Read-only integration contracts, three-way conflicts, and review freshness."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
import json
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
    EndmemberChangeSet, build_endmember_change_set, plan_endmember_integration,
)
from libreCalphad.databases.endmember_integration_io import load_endmember_change_set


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
    assert result["application_status"] == "not_implemented"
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
                 "review_registry_keys", "trusted_inputs", "zero", "not_implemented"):
        assert term in text
