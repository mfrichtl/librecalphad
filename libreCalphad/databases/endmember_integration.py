"""Immutable scoped change sets, planning, and authorized detached application.

No live installation, expression parsing, plugin discovery, fitting, or approval.
Loaded objects are snapshotted, never retained. Engines load only on invocation.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math

from libreCalphad.databases.endmember_audit import _json_snapshot, _require_text
from libreCalphad.databases.endmember_audit_values import _model_snapshot
from libreCalphad.databases.endmember_implementation import (
    EndmemberImplementationPlan, _array, _freeze, _metadata,
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _strict_json(text, *, model_bounds=False):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r}.")
            result[key] = value
        return result

    def reject(value):
        if model_bounds and value in ("Infinity", "-Infinity"):
            return float(value)
        raise ValueError(f"Nonfinite JSON value {value!r} is not allowed.")

    value = json.loads(text, object_pairs_hook=pairs, parse_constant=reject)
    return (_model_snapshot(value, "registry") if model_bounds else
            _json_snapshot(value, "JSON input"))


def _expression(value):
    from libreCalphad.databases.endmember_runtime_audit import (
        _expression_snapshot, _normalized_expression_key,
    )

    result = _expression_snapshot(value, "representation_normalized")
    if result is None:
        raise ValueError("Unsupported expression; no string parser is inferred.")
    expression, evidence = result

    def encode(node):
        if isinstance(node, tuple):
            return [encode(child) for child in node]
        if isinstance(node, type):
            return {"function": node.__module__ + "." + node.__qualname__}
        return node

    return {"key": encode(_normalized_expression_key(expression)),
            "dependencies": sorted(str(s) for s in expression.free_symbols),
            **evidence}


def _registry_value(value):
    # Encode input types as well as display evidence: an explicit report tag or
    # string is NOT the same input as a numeric infinite temperature bound.
    display = _model_snapshot(value, "registry", for_report=True)

    def encode(item):
        if isinstance(item, dict):
            return ["object", [[k, encode(v)] for k, v in sorted(item.items())]]
        if isinstance(item, (list, tuple)):
            return ["array", [encode(v) for v in item]]
        if type(item) is float and not math.isfinite(item):
            return ["numeric_bound", "Infinity" if item > 0 else "-Infinity"]
        return [type(item).__name__, item]

    return {"value": display, "input_structure": encode(value)}


def _state(dbf, registry):
    if not isinstance(registry, dict) or any(not isinstance(k, str) for k in registry):
        raise TypeError("registry must be a dictionary with string keys.")
    records = []
    for record in dbf._parameters.all():
        records.append({
            "phase": record["phase_name"],
            "constituent_array": [list(row) for row in _array(record)],
            "parameter_type": record["parameter_type"],
            "parameter_order": int(record["parameter_order"]),
            "metadata": _json_snapshot(_freeze({
                k: v for k, v in record.items() if k != "parameter"
            }), "parameter metadata"),
            "expression": _expression(record["parameter"]),
        })
    return {
        "parameters": sorted(records, key=lambda r: _canonical(_meaning(r))),
        "symbols": {name: _expression(expr) for name, expr in dbf.symbols.items()},
        "registry": {key: _registry_value(v) for key, v in registry.items()},
        "phases": {name: {
            "site_ratios": list(phase.sublattices),
            "constituents": [sorted(s.name for s in row) for row in phase.constituents],
            "definition": _json_snapshot(_freeze(phase.__dict__), "phase metadata"),
        } for name, phase in dbf.phases.items()},
        "SER": _json_snapshot(_freeze(dbf.refstates), "SER metadata"),
        "metadata": _json_snapshot(_metadata(dbf), "database metadata"),
    }


def _meaning(value):
    """Comparison keys exclude display spelling, never masks or numeric edits."""
    if isinstance(value, dict):
        if set(value) == {"key", "dependencies", "text", "structure"}:
            return {"expression_key": value["key"]}
        return {k: _meaning(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_meaning(v) for v in value]
    return value


def _equal(left, right):
    return _canonical(_meaning(left)) == _canonical(_meaning(right))


def _matches(record, plan, kind=None):
    return (record["phase"] == plan.target.phase and
            record["constituent_array"] == plan.target.to_dict()["constituent_array"]
            and (kind is None or record["parameter_type"] == kind))


def _identities(plan):
    return ([{"kind": "parameter", "parameter_type": k} for k in plan.parameter_types]
            + [{"kind": "symbol", "name": n} for n in plan.symbols]
            + [{"kind": "registry", "name": k} for k in plan.registry_keys])


def _resource(state, identity, plan):
    kind = identity["kind"]
    if kind == "parameter":
        return [r for r in state["parameters"]
                if _matches(r, plan, identity["parameter_type"])]
    table = state["symbols" if kind == "symbol" else "registry"]
    name = identity["name"]
    return {"present": True, "value": table[name]} if name in table else {
        "present": False,
    }


def _closure(state, roots):
    result = {}
    pending = set(roots) - {"T", "P", "N"}
    active = set()

    def visit(name):
        if name in active:
            raise ValueError("Cyclic symbol dependencies refused.")
        if name in result or name in ("T", "P", "N"):
            return
        if name not in state["symbols"]:
            raise ValueError(f"Unresolved symbol dependency {name!r}.")
        active.add(name)
        value = state["symbols"][name]
        for child in value["dependencies"]:
            visit(child)
        active.remove(name)
        result[name] = value

    for name in sorted(pending):
        visit(name)
    return result


def _impact(before, after, plan):
    changed = {name for name in plan.symbols
               if not _equal(before["symbols"].get(name), after["symbols"].get(name))}
    affected = set(changed)
    definitions = list(before["symbols"].items()) + list(after["symbols"].items())
    while True:
        expanded = affected | {name for name, value in definitions
                               if set(value["dependencies"]) & affected}
        if expanded == affected:
            break
        affected = expanded
    consumers = []
    for row in before["parameters"]:
        dependencies = set(row["expression"]["dependencies"]) & affected
        selected = _matches(row, plan) and row["parameter_type"] in plan.parameter_types
        if dependencies and not selected:
            consumers.append({"record": row, "affected_symbols": sorted(dependencies),
                              "thermodynamic_status": "not_checked"})
    return {"changed_symbols": sorted(changed), "transitive_symbols": sorted(affected),
            "parameter_consumers": consumers}


def _context(state, phases, registry_keys):
    records = [r for r in state["parameters"] if r["phase"] in phases]
    dependencies = {s for r in records for s in r["expression"]["dependencies"]}
    return {"phases": {p: state["phases"].get(p) for p in sorted(phases)},
            "parameters": records, "symbols": _closure(state, dependencies),
            "SER": state["SER"],
            "registry": {k: state["registry"].get(k) for k in registry_keys}}


def _overlay(state, operations, side, plan):
    result = deepcopy(state)
    for operation in operations:
        identity, value = operation["identity"], operation[side]
        kind = identity["kind"]
        if kind == "parameter":
            result["parameters"] = [r for r in result["parameters"]
                                    if not _matches(
                                        r, plan, identity["parameter_type"],
                                    )]
            result["parameters"].extend(deepcopy(value))
        else:
            table = result["symbols" if kind == "symbol" else "registry"]
            if value["present"]:
                table[identity["name"]] = deepcopy(value["value"])
            else:
                table.pop(identity["name"], None)
    result["parameters"].sort(key=lambda r: _canonical(_meaning(r)))
    return result


def _validate_proposal(baseline, proposed, plan):
    for state in (baseline, proposed):
        phase = state["phases"].get(plan.target.phase)
        if (phase is None or phase["site_ratios"] != list(plan.site_ratios) or
            len(phase["constituents"]) != len(plan.target.constituent_array) or any(
                row[0] not in allowed for row, allowed in zip(
                    plan.target.constituent_array, phase["constituents"],
                )
            )):
            raise ValueError("Target phase/ordered endmember/site ratios do not match.")
        for kind in (*plan.parameter_types, *plan.absent_parameter_types):
            matches = [r for r in state["parameters"] if _matches(r, plan, kind)]
            if kind in plan.absent_parameter_types and matches:
                raise ValueError(f"Forbidden {kind} contribution in change set.")
            if len(matches) > 1 or any(r["parameter_order"] != 0 for r in matches):
                raise ValueError("Duplicate/nonzero-order selected records refused.")
            if state is proposed and kind in plan.parameter_types and len(matches) != 1:
                raise ValueError("One proposed record per selected type required.")
    if baseline["metadata"] != proposed["metadata"]:
        raise ValueError("Proposal must preserve phase definitions, SER, and metadata.")
    for name in plan.symbols:
        if name not in proposed["symbols"]:
            raise ValueError(f"Missing proposed symbol {name!r}.")
    for key in plan.registry_keys:
        if key not in proposed["registry"]:
            raise ValueError(f"Missing proposed registry key {key!r}.")
    operations = [{"identity": identity,
                   "baseline": _resource(baseline, identity, plan),
                   "proposed": _resource(proposed, identity, plan)}
                  for identity in _identities(plan)]
    expected = _overlay(baseline, operations, "proposed", plan)
    if not _equal(expected, proposed):
        raise ValueError("Proposal changed content outside the declared scope.")
    selected = [r for r in proposed["parameters"] if _matches(r, plan)
                and r["parameter_type"] in plan.parameter_types]
    roots = set(plan.symbols) | {s for r in selected
                               for s in r["expression"]["dependencies"]}
    dependencies = _closure(proposed, roots)
    for name, value in dependencies.items():
        if (name not in plan.symbols and
            not _equal(baseline["symbols"].get(name), value)):
            raise ValueError(f"Dependency {name!r} needs explicit symbol scope.")
    return operations, {k: v for k, v in dependencies.items() if k not in plan.symbols}


@dataclass(frozen=True)
class EndmemberChangeSet:
    """Detached strict-JSON snapshot; integrity hashes are not authenticity/approval.

    Use build_endmember_change_set or from_dict. Text expressions are evidence,
    never executable models. No method applies or accepts this proposal.
    """

    _snapshot: str = field(repr=False)

    def __post_init__(self):
        data = _strict_json(self._snapshot)
        fields = {"schema_version", "assessment_status", "comparison", "plan",
                  "source", "operations", "guards", "symbol_impact", "review_scope",
                  "review_context", "review_findings", "limitations", "fingerprints",
                  "sha256"}
        if not isinstance(data, dict) or set(data) != fields:
            raise ValueError("Invalid change-set schema fields.")
        if (data["schema_version"] != "1.0" or data["assessment_status"] != "unapproved"
            or data["comparison"] != {
                "kind": "representation_normalized",
                "relative_tolerance": 0, "absolute_tolerance": 0,
            }):
            raise ValueError("Unsupported change-set version/status/comparison.")
        mappings = ("plan", "source", "guards", "symbol_impact", "review_scope",
                    "review_context", "fingerprints")
        if (any(not isinstance(data[k], dict) for k in mappings) or
            any(not isinstance(data[k], list) for k in (
                "operations", "review_findings", "limitations",
            ))):
            raise ValueError("Invalid change-set object/sequence fields.")
        if set(data["guards"]) != {"phase", "SER", "dependencies"}:
            raise ValueError("Invalid change-set guards.")
        for name in ("review_context", "fingerprints"):
            if set(data[name]) != {"baseline_sha256", "proposed_sha256"}:
                raise ValueError(f"Invalid {name} fingerprints.")
        if set(data["review_scope"]) != {"phases", "registry_keys"} or any(
            not isinstance(v, list) or any(not isinstance(n, str) or not n.strip()
                                          for n in v)
            for v in data["review_scope"].values()
        ):
            raise ValueError("Invalid review scope.")
        source = data["source"]
        _require_text(source.get("identifier"), "source identifier")
        if source.get("mode") not in (
            "hypothetical_preview", "implementation_review", "supplied_proposal",
        ) or source.get("integrity") not in (
            "not_checked_supplied_objects", "hash_verified_bundle",
        ):
            raise ValueError("Invalid source mode/integrity status.")
        if any(not isinstance(o, dict) or set(o) != {
            "identity", "baseline", "proposed",
        } for o in data["operations"]):
            raise ValueError("Invalid change-set operation fields.")
        plan = EndmemberImplementationPlan(**{
            **data["plan"], "target": _target(data["plan"]["target"]),
        })
        if [o["identity"] for o in data["operations"]] != _identities(plan):
            raise ValueError("Change-set operations must match the declared scope.")
        if data["sha256"] != _digest({k: v for k, v in data.items() if k != "sha256"}):
            raise ValueError("Change-set integrity hash mismatch.")
        object.__setattr__(self, "_snapshot", _canonical(data))

    @classmethod
    def from_dict(cls, snapshot: dict) -> "EndmemberChangeSet":
        """Restore finite JSON evidence without parsing symbolic strings."""
        return cls(_canonical(_json_snapshot(snapshot, "change set")))

    def to_dict(self) -> dict:
        """Return detached evidence, including a canonical content hash."""
        return json.loads(self._snapshot)


def _target(value):
    from libreCalphad.databases.endmember_audit import EndmemberTarget
    return EndmemberTarget(**value)


def build_endmember_change_set(
    baseline, proposed, *, plan: EndmemberImplementationPlan,
    baseline_registry: dict, proposed_registry: dict, source_id: str,
    source_mode: str, review_findings: list | tuple = (),
    limitations: list | tuple = (), review_phases: list | tuple = (),
    review_registry_keys: list | tuple = (),
) -> EndmemberChangeSet:
    """Snapshot a full scoped proposal; source-object integrity is not checked.

    Proposed must preserve all unselected baseline content. Additional comparator
    phases/registry keys must be explicit; no meanings are inferred from Fe names.
    """
    if not isinstance(plan, EndmemberImplementationPlan):
        raise TypeError("plan must be an EndmemberImplementationPlan.")
    _require_text(source_id, "source_id")
    if source_mode not in ("hypothetical_preview", "implementation_review",
                           "supplied_proposal"):
        raise ValueError("Explicit source_mode must identify preview/review/proposal.")
    for name, values in (("review_phases", review_phases),
                         ("review_registry_keys", review_registry_keys),
                         ("limitations", limitations)):
        if not isinstance(values, (list, tuple)):
            raise TypeError(f"{name} must be a sequence.")
        for value in values:
            _require_text(value, name)
    if not isinstance(review_findings, (list, tuple)):
        raise TypeError("review_findings must be a sequence of supplied JSON findings.")
    before = _state(baseline, baseline_registry)
    after = _state(proposed, proposed_registry)
    operations, dependencies = _validate_proposal(before, after, plan)
    impact = _impact(before, after, plan)
    phases = sorted({plan.target.phase, *review_phases} | {
        c["record"]["phase"] for c in impact["parameter_consumers"]
    })
    keys = sorted(set(plan.registry_keys) | set(review_registry_keys))
    if any(p not in before["phases"] for p in phases):
        raise ValueError("Every declared review phase must exist in the baseline.")
    if any(k not in before["registry"] and k not in after["registry"] for k in keys):
        raise ValueError("Every declared review registry key needs supplied evidence.")
    data = {
        "schema_version": "1.0", "assessment_status": "unapproved",
        "comparison": {"kind": "representation_normalized",
                       "relative_tolerance": 0, "absolute_tolerance": 0},
        "plan": plan.to_dict(),
        "source": {"identifier": source_id, "mode": source_mode,
                   "integrity": "not_checked_supplied_objects"},
        "operations": operations,
        "guards": {"phase": before["phases"][plan.target.phase],
                   "SER": before["SER"], "dependencies": dependencies},
        "symbol_impact": impact,
        "review_scope": {"phases": phases, "registry_keys": keys},
        "review_context": {
            "baseline_sha256": _digest(_meaning(_context(before, phases, keys))),
            "proposed_sha256": _digest(_meaning(_context(after, phases, keys))),
        },
        "review_findings": _json_snapshot(review_findings, "review_findings"),
        "limitations": list(limitations),
        "fingerprints": {"baseline_sha256": _digest(_meaning(before)),
                         "proposed_sha256": _digest(_meaning(after))},
    }
    return _change_set(data)


def _change_set(data):
    data = deepcopy(data)
    data.pop("sha256", None)
    data["sha256"] = _digest(data)
    return EndmemberChangeSet.from_dict(data)


def plan_endmember_integration(
    change_set: EndmemberChangeSet, current, *, current_registry: dict,
) -> dict:
    """Read-only three-way comparison; no plan status authorizes application.

    Exact normalized numeric comparisons avoid nontransitive tolerant merges.
    Guards include the target phase, all SER metadata, and unselected dependencies.
    Review freshness covers supplied phases/dependencies/registry keys only.
    """
    if not isinstance(change_set, EndmemberChangeSet):
        raise TypeError("change_set must be an EndmemberChangeSet.")
    data = change_set.to_dict()
    plan = EndmemberImplementationPlan(**{
        **data["plan"], "target": _target(data["plan"]["target"]),
    })
    state = _state(current, current_registry)
    entries = []
    for operation in data["operations"]:
        value = _resource(state, operation["identity"], plan)
        baseline, proposed = operation["baseline"], operation["proposed"]
        if _equal(value, proposed):
            status = "unchanged" if _equal(baseline, proposed) else "already_applied"
        else:
            status = "ready" if _equal(value, baseline) else "conflict"
        entries.append({**operation, "current": value, "status": status})
    guards = []
    for name, expected, value in (
        ("target_phase", data["guards"]["phase"],
         state["phases"].get(plan.target.phase)),
        ("SER", data["guards"]["SER"], state["SER"]),
        *(("dependency:" + name, expected, state["symbols"].get(name))
          for name, expected in data["guards"]["dependencies"].items()),
        *(("absent_parameter:" + kind, [], [r for r in state["parameters"]
                                           if _matches(r, plan, kind)])
          for kind in plan.absent_parameter_types),
    ):
        guards.append({"name": name, "expected": expected, "current": value,
                       "status": "unchanged" if _equal(expected, value) else
                       "conflict"})
    before = _overlay(state, data["operations"], "baseline", plan)
    after = _overlay(state, data["operations"], "proposed", plan)
    impact = _impact(before, after, plan)
    impact_changed = not _equal(impact, data["symbol_impact"])
    phases = sorted(set(data["review_scope"]["phases"]) | {
        c["record"]["phase"] for c in impact["parameter_consumers"]
    })
    keys = data["review_scope"]["registry_keys"]
    reasons = ["shared_symbol_inventory_changed"] if impact_changed else []
    for side, hypothetical in (("baseline", before), ("proposed", after)):
        try:
            fingerprint = _digest(_meaning(_context(hypothetical, phases, keys)))
        except ValueError:
            reasons.append(side + "_dependencies_unavailable")
        else:
            if fingerprint != data["review_context"][side + "_sha256"]:
                reasons.append(side + "_review_context_changed")
    conflict = any(e["status"] == "conflict" for e in entries + guards)
    if conflict:
        reasons.append("resource_or_guard_conflict")
    statuses = {e["status"] for e in entries}
    status = "conflict" if conflict else (
        "ready" if "ready" in statuses else
        "already_applied" if "already_applied" in statuses else "no_changes"
    )
    result = {
        "schema_version": "1.0", "assessment_status": "unapproved",
        "application_status": "not_performed", "status": status,
        "change_set_sha256": data["sha256"], "source": data["source"],
        "comparison": data["comparison"], "entries": entries, "guards": guards,
        "current_sha256": _digest(_meaning(state)),
        "symbol_impact": impact, "shared_symbol_inventory_changed": impact_changed,
        "review_freshness": {"status": "stale" if reasons else "unchanged",
                             "reasons": reasons,
                             "supplied_finding_count": len(data["review_findings"]),
                             "scope": {"phases": phases, "registry_keys": keys}},
        "review_findings": data["review_findings"],
        "source_limitations": data["limitations"],
        "not_checked": ["scientific acceptance", "thermodynamic equivalence",
                        "external experimental/source/software freshness",
                        "live installation or acknowledgment of shared effects"],
    }
    return _json_snapshot(result, "integration plan")


def _application_requirements(data):
    nonconverged = False
    declared_phases = set()
    for finding in data["review_findings"]:
        if not isinstance(finding, dict):
            continue
        evidence = finding.get("evidence", {})
        if not isinstance(evidence, dict):
            continue
        optimizer = evidence.get("optimizer", {})
        nonconverged |= (evidence.get("candidate_outcome") == "not_converged" or
                         evidence.get("outcome") == "not_converged" or
                         (isinstance(optimizer, dict) and
                          optimizer.get("performed") is True and
                          optimizer.get("success") is False))
        if finding.get("kind") == "source_context":
            configuration = evidence.get("configuration", {})
            if not isinstance(configuration, dict):
                raise ValueError("Source context configuration must be an object.")
            endpoints = configuration.get("endmembers", {})
            if not isinstance(endpoints, dict) or any(
                not isinstance(e, dict) or not isinstance(e.get("target"), dict) or
                not isinstance(e["target"].get("phase"), str) or
                not e["target"]["phase"].strip() for e in endpoints.values()
            ):
                raise ValueError("Source context requires explicit endpoint phases.")
            declared_phases.update(e["target"]["phase"] for e in endpoints.values())
    missing = declared_phases - set(data["review_scope"]["phases"])
    if missing:
        raise ValueError(
            "Reload the change set with review_phases covering source context: "
            + ", ".join(sorted(missing))
        )
    return nonconverged


def apply_endmember_integration(
    change_set: EndmemberChangeSet, current, proposed, *, current_registry: dict,
    proposed_registry: dict, authorized_change_set_sha256: str,
    expected_current_sha256: str, application_reason: str,
    acknowledge_shared_symbols: bool = False, acknowledge_nonconverged: bool = False,
) -> tuple:
    """Return detached database/registry copies using unchanged supplied review.

    Authorization is bound to the change-set hash and current planning fingerprint.
    Proposed must be the original loaded source, not rebuilt expression strings.
    Conflicts/stale contexts are refused; no fitting or scientific evaluation runs.
    Source previews stay hypothetical without shared-effect acknowledgment. Other
    sources require fresh acknowledgment of shared effects. Known nonconvergence
    requires fresh acknowledgment in either mode.
    No source mode or acknowledgment grants scientific acceptance/live installation.
    """
    if not isinstance(change_set, EndmemberChangeSet):
        raise TypeError("change_set must be an EndmemberChangeSet.")
    _require_text(application_reason, "application_reason")
    for name, value in (("acknowledge_shared_symbols", acknowledge_shared_symbols),
                         ("acknowledge_nonconverged", acknowledge_nonconverged)):
        if type(value) is not bool:
            raise ValueError(f"{name} must be boolean.")
    data = change_set.to_dict()
    if authorized_change_set_sha256 != data["sha256"]:
        raise ValueError("Application authorization must match the change-set hash.")
    source = _state(proposed, proposed_registry)
    if _digest(_meaning(source)) != data["fingerprints"]["proposed_sha256"]:
        raise ValueError("Proposed database/registry differs from the reviewed source.")
    current_state = _state(current, current_registry)
    planning = plan_endmember_integration(
        change_set, current, current_registry=current_registry,
    )
    if (expected_current_sha256 != planning["current_sha256"] or
        _digest(_meaning(current_state)) != planning["current_sha256"]):
        raise ValueError("Current destination changed; re-run integration planning.")
    if planning["status"] == "conflict":
        raise ValueError("Integration conflicts must be resolved before application.")
    if planning["review_freshness"]["status"] != "unchanged":
        raise ValueError(
            "Relevant review context is stale: "
            + ", ".join(planning["review_freshness"]["reasons"])
        )
    nonconverged = _application_requirements(data)
    if nonconverged and acknowledge_nonconverged is not True:
        raise ValueError("Known non-convergence requires fresh acknowledgment.")
    preview = data["source"]["mode"] == "hypothetical_preview"
    shared = bool(planning["symbol_impact"]["parameter_consumers"])
    if preview and acknowledge_shared_symbols:
        raise ValueError("A source preview cannot acknowledge/promote shared effects.")
    if not preview and shared and acknowledge_shared_symbols is not True:
        raise ValueError("Shared-symbol consumers require fresh acknowledgment.")
    from libreCalphad.databases.endmember_implementation import (
        apply_endmember_implementation, preview_endmember_implementation,
    )

    scope = EndmemberImplementationPlan(**{
        **data["plan"], "target": _target(data["plan"]["target"]),
    })
    arguments = {"plan": scope, "registry": current_registry,
                 "generated_registry": proposed_registry}
    if preview:
        result, registry, transfer = preview_endmember_implementation(
            current, proposed, **arguments,
        )
    else:
        result, registry, transfer = apply_endmember_implementation(
            current, proposed, **arguments,
            acknowledge_shared_symbols=acknowledge_shared_symbols,
        )
    expected = _overlay(current_state, data["operations"], "proposed", scope)
    result_state = _state(result, registry)
    if not _equal(expected, result_state):
        raise RuntimeError("Result differs from the authorized scoped change.")
    if (not _equal(current_state, _state(current, current_registry)) or
        not _equal(source, _state(proposed, proposed_registry))):
        raise RuntimeError("An application input changed during scoped transfer.")
    evidence = {
        "schema_version": "1.0", "assessment_status": "unapproved",
        "mode": "hypothetical_preview" if preview else "scoped_application",
        "application_status": "applied_to_detached_copy",
        "installation_status": "not_performed", "source": data["source"],
        "authorized_change_set_sha256": data["sha256"],
        "expected_current_sha256": expected_current_sha256,
        "result_sha256": _digest(_meaning(result_state)),
        "application_reason": application_reason, "planning": planning,
        "transfer": transfer, "scoped_postcondition": "passed",
        "acknowledge_shared_symbols": acknowledge_shared_symbols,
        "shared_symbol_acknowledgment_required": shared,
        "acknowledge_nonconverged": acknowledge_nonconverged,
        "nonconvergence_acknowledgment_required": nonconverged,
        "review_reuse": {
            "status": "reused_supplied_evidence" if data["review_findings"] else
            "not_checked_no_findings",
            "scope": planning["review_freshness"]["scope"],
            "scientific_recalculation_performed": False,
            "scientific_acceptance": "not_checked",
        },
    }
    return result, registry, _json_snapshot(evidence, "scoped application")
