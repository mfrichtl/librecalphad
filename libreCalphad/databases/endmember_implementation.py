"""Scoped transfer of generated endmember records, independent of fit engines.

No file I/O, plugin discovery, fitting, Gibbs integration, or approval. Generation
adapters supply a database and registry; this layer copies only a declared scope.
Scientific dependencies are not imported until application.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import math

from libreCalphad.databases.endmember_audit import EndmemberTarget, _require_text


@dataclass(frozen=True)
class EndmemberImplementationPlan:
    """Explicit replacement scope for one ordered endmember, unary or compound.

    Parameter types select one direct order-zero record each. Absent types must
    already be absent, not silently deleted. Symbol and registry names are opaque;
    reference conventions, site ratios, and normalization are never inferred.
    """

    target: EndmemberTarget
    site_ratios: tuple[float, ...]
    parameter_types: tuple[str, ...]
    absent_parameter_types: tuple[str, ...]
    symbols: tuple[str, ...]
    registry_keys: tuple[str, ...]
    normalization_basis: str
    reference_convention: str
    review_reason: str

    def __post_init__(self):
        if not isinstance(self.target, EndmemberTarget):
            raise TypeError("target must be an EndmemberTarget.")
        for name in ("normalization_basis", "reference_convention", "review_reason"):
            _require_text(getattr(self, name), name)
        ratios = self.site_ratios
        if (not isinstance(ratios, (list, tuple)) or
            len(ratios) != len(self.target.constituent_array) or any(
                type(value) not in (int, float) or not math.isfinite(value)
                or value <= 0 for value in ratios
            )):
            raise ValueError("Explicit positive finite site ratios required.")
        object.__setattr__(self, "site_ratios", tuple(ratios))
        for name in ("parameter_types", "absent_parameter_types", "symbols",
                     "registry_keys"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)):
                raise TypeError(f"{name} must be a sequence of names.")
            for value in values:
                _require_text(value, name)
            if len(set(values)) != len(values):
                raise ValueError(f"Duplicate {name} are not allowed.")
            object.__setattr__(self, name, tuple(values))
        if not self.parameter_types or not self.registry_keys:
            raise ValueError("Nonempty parameter and registry scopes required.")
        if set(self.parameter_types) & set(self.absent_parameter_types):
            raise ValueError("Replaced and absent parameter types must be disjoint.")

    def to_dict(self) -> dict:
        return {"target": self.target.to_dict(), **{
            key: list(getattr(self, key)) for key in (
                "site_ratios", "parameter_types", "absent_parameter_types",
                "symbols", "registry_keys",
            )
        }, **{key: getattr(self, key) for key in (
            "normalization_basis", "reference_convention", "review_reason",
        )}}


def _array(record):
    return tuple(tuple(s.name for s in row) for row in record["constituent_array"])


def _target_record(record, target):
    return (record["phase_name"] == target.phase and
            _array(record) == target.constituent_array)


def _selected(record, plan):
    return (_target_record(record, plan.target) and
            record["parameter_type"] in plan.parameter_types)


def _freeze(value):
    """Exact in-memory preservation fingerprint, not an expression comparator."""
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_freeze(v) for v in value), key=repr))
    return repr(value)


def _metadata(dbf):
    return _freeze({
        key: ({name: phase.__dict__ for name, phase in value.items()}
              if key == "phases" else value)
        for key, value in dbf.__dict__.items()
        if key not in ("symbols", "_parameters")
    })


def _copy_database(dbf):
    # pycalphad Database.__deepcopy__ copies the parameter table but SHARES
    # symbols, phases, refstates, and other attributes. Do not use it here.
    result = type(dbf)()
    for key, value in dbf.__dict__.items():
        if key != "_parameters":
            setattr(result, key, deepcopy(value))
    result._parameters.insert_multiple([
        deepcopy(dict(r)) for r in dbf._parameters.all()
    ])
    return result


def _check_phase(dbf, plan):
    phase = dbf.phases.get(plan.target.phase)
    if phase is None or tuple(phase.sublattices) != plan.site_ratios:
        raise ValueError("Seed/generated phase must match declared site ratios.")
    if (len(phase.constituents) != len(plan.target.constituent_array) or any(
        row[0] not in {s.name for s in allowed}
        for row, allowed in zip(plan.target.constituent_array, phase.constituents)
    )):
        raise ValueError("Ordered target is not present in the phase constituents.")
    return phase


def _dependencies(expression):
    return {str(symbol) for symbol in getattr(expression, "free_symbols", ())}


def _check_dependencies(seed, generated, plan, records):
    # Every imported expression must resolve against the declared generated
    # symbols or an unchanged seed definition. Do not silently copy dependencies.
    from libreCalphad.databases.endmember_runtime_audit import _expression_snapshot

    def require_expression(expression):
        if _expression_snapshot(expression, "symbolic_structure") is None:
            raise ValueError("Unsupported generated expression; no parser is inferred.")

    roots = set(plan.symbols)
    for record in records:
        require_expression(record["parameter"])
        roots.update(_dependencies(record["parameter"]))
    seen, active = set(), set()

    def visit(name):
        if name in active:
            raise ValueError("Cyclic generated symbol dependencies refused.")
        if name in seen or name in ("T", "P", "N"):
            return
        if name not in generated.symbols:
            raise ValueError(f"Unresolved generated symbol {name!r}.")
        expression = generated.symbols[name]
        require_expression(expression)
        if name not in plan.symbols and (
            name not in seed.symbols or seed.symbols[name] != expression
        ):
            raise ValueError(f"Dependency {name!r} needs an explicit symbol scope.")
        active.add(name)
        for child in _dependencies(expression):
            visit(child)
        active.remove(name)
        seen.add(name)

    for root in roots:
        visit(root)


def _symbol_consumers(seed, generated, changed, plan):
    affected = set(changed)
    # Follow reverse dependencies in BOTH versions; aliases can hide effects on
    # unrelated phases and interactions even when their records stay unchanged.
    definitions = list(seed.symbols.items()) + list(generated.symbols.items())
    while True:
        expanded = affected | {name for name, expr in definitions
                               if _dependencies(expr) & affected}
        if expanded == affected:
            break
        affected = expanded
    consumers = []
    for record in seed._parameters.all():
        dependencies = _dependencies(record["parameter"]) & affected
        if not _selected(record, plan) and dependencies:
            consumers.append({
                "phase": record["phase_name"],
                "constituent_array": [list(row) for row in _array(record)],
                "parameter_type": record["parameter_type"],
                "parameter_order": int(record["parameter_order"]),
                "expression": str(record["parameter"]),
                "affected_symbols": sorted(dependencies),
                "thermodynamic_status": "not_checked",
            })
    return {"changed_symbols": sorted(changed),
            "transitive_symbols": sorted(affected), "parameter_consumers": consumers}


def inspect_endmember_symbol_impact(
    seed, generated, *, plan: EndmemberImplementationPlan,
) -> dict:
    """Inventory structural shared-symbol consumers without changing either database.

    Follows aliases in the seed and generated definitions. This is potential
    dependency impact, not a calculation of alloy/interphase thermodynamics.
    """
    if not isinstance(plan, EndmemberImplementationPlan):
        raise TypeError("plan must be an EndmemberImplementationPlan.")
    for name in plan.symbols:
        if name not in generated.symbols:
            raise ValueError(f"Generated symbol {name!r} is missing.")
    changed = {name for name in plan.symbols if name not in seed.symbols
               or seed.symbols[name] != generated.symbols[name]}
    return _symbol_consumers(seed, generated, changed, plan)


def apply_endmember_implementation(
    seed, generated, *, plan: EndmemberImplementationPlan,
    registry: dict, generated_registry: dict,
    acknowledge_shared_symbols: bool = False,
) -> tuple:
    """Return (database copy, registry copy, evidence); never mutate supplied inputs.

    The producer owns thermodynamic generation (LCRefState for unary references).
    This function transfers generated records, not integrated/direct unary Gibbs
    expressions. Compound producers use the same scope without unary key guesses.
    Raw-record preservation does NOT mean unaffected thermodynamic behavior.
    """
    return _transfer_endmember(
        seed, generated, plan=plan, registry=registry,
        generated_registry=generated_registry,
        acknowledge_shared_symbols=acknowledge_shared_symbols, preview_only=False,
    )


def preview_endmember_implementation(
    seed, generated, *, plan: EndmemberImplementationPlan,
    registry: dict, generated_registry: dict,
) -> tuple:
    """Build a detached hypothetical copy for review WITHOUT shared-effect approval.

    This does not acknowledge shared-symbol effects or authorize installation.
    File orchestration must label these outputs as previews, not implementations.
    """
    return _transfer_endmember(
        seed, generated, plan=plan, registry=registry,
        generated_registry=generated_registry,
        acknowledge_shared_symbols=False, preview_only=True,
    )


def _transfer_endmember(
    seed, generated, *, plan, registry, generated_registry,
    acknowledge_shared_symbols, preview_only,
):
    if not isinstance(plan, EndmemberImplementationPlan):
        raise TypeError("plan must be an EndmemberImplementationPlan.")
    if not isinstance(registry, dict) or not isinstance(generated_registry, dict):
        raise TypeError("Both registries must be dictionaries.")
    source_phase = _check_phase(seed, plan)
    generated_phase = _check_phase(generated, plan)
    if source_phase.model_hints != generated_phase.model_hints:
        raise ValueError("Generated phase hints differ; phase-wide changes refused.")
    records = generated._parameters.all()
    for kind in (*plan.parameter_types, *plan.absent_parameter_types):
        for dbf in (seed, generated):
            matches = [r for r in dbf._parameters.all()
                       if _target_record(r, plan.target)
                       and r["parameter_type"] == kind]
            if kind in plan.absent_parameter_types and matches:
                raise ValueError(f"Forbidden existing/generated {kind} contribution.")
            if len(matches) > 1 or any(r["parameter_order"] != 0 for r in matches):
                raise ValueError(f"Ambiguous/nonzero-order {kind} records refused.")
            if dbf is generated and kind in plan.parameter_types and len(matches) != 1:
                raise ValueError(f"Exactly one generated {kind} record required.")
    selected = [r for r in records if _selected(r, plan)]
    for name in plan.symbols:
        if name not in generated.symbols:
            raise ValueError(f"Generated symbol {name!r} is missing.")
    for key in plan.registry_keys:
        if key not in generated_registry:
            raise ValueError(f"Generated registry key {key!r} is missing.")
    _check_dependencies(seed, generated, plan, selected)
    impact = inspect_endmember_symbol_impact(seed, generated, plan=plan)
    if (impact["parameter_consumers"] and acknowledge_shared_symbols is not True
        and not preview_only):
        raise ValueError(
            "Shared symbols affect unselected records; acknowledgment required."
        )
    result = _copy_database(seed)
    ids = [r.doc_id for r in result._parameters.all() if _selected(r, plan)]
    result._parameters.remove(doc_ids=ids)
    for record in selected:
        result._parameters.insert(deepcopy(dict(record)))
    for name in plan.symbols:
        result.symbols[name] = deepcopy(generated.symbols[name])
    result_registry = deepcopy(registry)
    for key in plan.registry_keys:
        result_registry[key] = deepcopy(generated_registry[key])
    def untouched(db):
        return Counter(_freeze(dict(r)) for r in db._parameters.all()
                       if not _selected(r, plan))
    if (untouched(seed) != untouched(result) or _metadata(seed) != _metadata(result) or
        {k: v for k, v in seed.symbols.items() if k not in plan.symbols} !=
        {k: v for k, v in result.symbols.items() if k not in plan.symbols}):
        raise RuntimeError("Implementation changed content outside the declared scope.")
    evidence = {
        "plan": plan.to_dict(), "assessment_status": "unapproved",
        "mode": "hypothetical_preview" if preview_only else "implementation_review",
        "shared_symbol_acknowledgment_required": bool(impact["parameter_consumers"]),
        "unselected_records_preserved": True, "metadata_preserved": True,
        "unselected_registry_keys_preserved": True,
        "selected_record_count": len(selected),
        "replaced_record_count": len(ids), "symbol_impact": impact,
        "acknowledge_shared_symbols": acknowledge_shared_symbols is True,
        "not_checked": ["scientific acceptance", "alloy/interphase behavior",
                        "shared-symbol consumers' thermodynamic changes"],
    }
    return result, result_registry, evidence


def verify_implementation_roundtrip(
    expected, reloaded, *, relative_tolerance: float = 1e-8,
) -> dict:
    """Check all stored content after XML using representation-normalized values.

    Uses the audit expression convention (relative tolerance 1e-8, no absolute
    tolerance); this is representation evidence, not thermodynamic equivalence.
    Missing/extra records or changed metadata are errors, not a completed bundle.
    """
    from libreCalphad.databases.endmember_runtime_audit import (
        _effective_relative_tolerance, _expression_snapshot, _expressions_equal,
    )

    tolerance = _effective_relative_tolerance("representation_normalized",
                                             relative_tolerance)

    def equal(a, b):
        left = _expression_snapshot(a, "representation_normalized")
        right = _expression_snapshot(b, "representation_normalized")
        if left is None or right is None:
            raise ValueError("Unsupported expression in XML preservation check.")
        return _expressions_equal(left[0], right[0], "representation_normalized",
                                  relative_tolerance=tolerance)

    if _metadata(expected) != _metadata(reloaded):
        raise ValueError("Full database metadata changed during XML round-trip.")
    if expected.symbols.keys() != reloaded.symbols.keys() or any(
        not equal(expr, reloaded.symbols[name])
        for name, expr in expected.symbols.items()
    ):
        raise ValueError("Full database symbols changed during XML round-trip.")
    groups = []
    for dbf in (expected, reloaded):
        grouped = {}
        for record in dbf._parameters.all():
            key = _freeze({k: v for k, v in record.items() if k != "parameter"})
            grouped.setdefault(key, []).append(record["parameter"])
        groups.append(grouped)
    if groups[0].keys() != groups[1].keys():
        raise ValueError("Parameter identities changed during XML round-trip.")
    for key, left in groups[0].items():
        right = groups[1][key]
        # Bipartite matching: tolerant closeness is not transitive. Duplicates
        # are preserved, never summed or collapsed by parameter identity.
        assigned = {}

        def assign(i, visited):
            for j, expression in enumerate(right):
                if j in visited or not equal(left[i], expression):
                    continue
                visited.add(j)
                if j not in assigned or assign(assigned[j], visited):
                    assigned[j] = i
                    return True
            return False

        if len(left) != len(right) or not all(
            assign(i, set()) for i in range(len(left))
        ):
            raise ValueError("Parameter expressions changed during XML round-trip.")
    return {"status": "passed", "comparison": "representation_normalized",
            "relative_tolerance": tolerance, "absolute_tolerance": 0,
            "parameter_count": len(expected._parameters.all()),
            "symbol_count": len(expected.symbols), "metadata_preserved": True}
