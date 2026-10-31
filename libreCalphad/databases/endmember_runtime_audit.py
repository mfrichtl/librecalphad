"""Read-only registry-to-loaded-reference comparisons with caller-owned mapping.

No plugin discovery/import/reload, file access, or database generation is done.
The caller supplies a pure builder for the expected registry expression, including
any alias wrappers. Comparisons cover only the declared representation, not
thermodynamic equivalence, native contributions, or assessment approval.
"""

from collections.abc import Callable, Mapping
from fractions import Fraction
import math
from typing import Literal, TypeAlias

from libreCalphad.databases.endmember_audit import (
    AuditCheck,
    AuditFinding,
    JSONValue,
    _require_text,
)
from libreCalphad.databases.endmember_audit_values import _model_snapshot


RuntimeKey: TypeAlias = str | tuple["RuntimeKey", ...]
SymbolicComparison: TypeAlias = Literal[
    "symbolic_structure", "representation_normalized"
]
RuntimeComparison: TypeAlias = Literal[
    "symbolic_structure", "representation_normalized", "exact_text"
]
DEFAULT_RELATIVE_TOLERANCE = 1e-8


def _effective_relative_tolerance(comparison, value):
    if type(value) not in (int, float) or value < 0:
        raise ValueError("relative_tolerance must be a finite nonnegative number.")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("relative_tolerance must be a finite nonnegative number.")
    return float(value) if comparison == "representation_normalized" else 0.0


def _normalized_expression_key(expression):
    """Ignore numeric storage and commutative ordering, not numeric differences.

    Float atoms are mapped to their exact rational values, with no decimal
    rounding or nsimplify. Piecewise branch order, strictness, symbol assumptions,
    and noncommutative operand order are retained. No expressions are rebuilt or
    simplified, and no branches are combined/dropped.
    """
    import sympy as sp

    def key(node):
        if isinstance(node, (sp.Rational, sp.Float)):
            rational = sp.Rational(node)
            return ("number", int(rational.p), int(rational.q))
        if not node.args:
            return ("atom", sp.srepr(node))
        function, args = node.func, node.args
        if function in (sp.GreaterThan, sp.StrictGreaterThan):
            function = (sp.LessThan if function == sp.GreaterThan
                        else sp.StrictLessThan)
            args = tuple(reversed(args))
        children = tuple(key(child) for child in args)
        unordered = function in (sp.And, sp.Or) or (
            function in (sp.Add, sp.Mul) and node.is_commutative is True
        )
        if unordered:
            children = tuple(sorted(children, key=repr))
        return ("node", function, children, unordered)

    return key(expression)


def _normalized_keys_equal(expected, observed, tolerance):
    """Match corresponding numeric leaves, never conditions or branch structure."""
    import sympy as sp
    from sympy.functions.elementary.piecewise import ExprCondPair

    if expected == observed:
        return True
    if expected[0] != observed[0]:
        return False
    if expected[0] == "number":
        left, right = Fraction(*expected[1:]), Fraction(*observed[1:])
        return abs(left - right) <= tolerance * max(abs(left), abs(right))
    if expected[0] == "atom" or expected[1] != observed[1]:
        return False
    _, function, left, unordered = expected
    _, _, right, other_unordered = observed
    if len(left) != len(right) or unordered != other_unordered:
        return False
    if issubclass(function, sp.core.relational.Relational) or function in (
        sp.And, sp.Or
    ):
        tolerance = Fraction(0)
    if function == ExprCondPair:
        # Conditions and unconditional fallback values remain exact.
        branch_tolerance = Fraction(0) if left[1] == ("atom", "true") else tolerance
        return (
            _normalized_keys_equal(left[0], right[0], branch_tolerance)
            and _normalized_keys_equal(left[1], right[1], Fraction(0))
        )
    if function == sp.Pow:
        return (
            _normalized_keys_equal(left[0], right[0], tolerance)
            and _normalized_keys_equal(left[1], right[1], Fraction(0))
        )
    if not unordered:
        return all(_normalized_keys_equal(a, b, tolerance) for a, b in zip(left, right))

    # Tolerant equality is not transitive. Find a complete one-to-one matching
    # rather than relying on coefficient sorting or a greedy pairing.
    candidates = [
        [index for index, child in enumerate(right)
         if _normalized_keys_equal(item, child, tolerance)]
        for item in left
    ]
    assigned = {}
    def assign(index, visited):
        for candidate in candidates[index]:
            if candidate in visited:
                continue
            visited.add(candidate)
            if candidate not in assigned or assign(assigned[candidate], visited):
                assigned[candidate] = index
                return True
        return False
    return all(assign(index, set()) for index in range(len(left)))


def _expressions_equal(
    expected, observed, comparison, relative_tolerance=DEFAULT_RELATIVE_TOLERANCE
):
    if comparison == "representation_normalized":
        return _normalized_keys_equal(
            _normalized_expression_key(expected), _normalized_expression_key(observed),
            Fraction(relative_tolerance),
        )
    return expected == observed


def _key_snapshot(key: RuntimeKey) -> JSONValue:
    if isinstance(key, str):
        _require_text(key, "runtime_key component")
        return key
    if isinstance(key, tuple) and key:
        return [_key_snapshot(component) for component in key]
    raise ValueError(
        "runtime_key must be a nonempty string or nested tuple of strings."
    )


def _expression_snapshot(value, comparison):
    """Return a comparison object and explicit JSON evidence, or unsupported."""
    if type(value) is float and not math.isfinite(value):
        raise ValueError("Reference expressions must not contain nonfinite values.")
    if comparison == "exact_text":
        if not isinstance(value, str) or not value.strip():
            return None
        return value, {"text": value}

    # Import symbolic backends only when the caller requests this convention.
    # Restrict conversion to known objects: never sympify strings or arbitrary
    # objects with a parser/string fallback.
    import symengine as se
    import sympy as sp

    if isinstance(value, sp.Expr):
        expression = value
    elif isinstance(value, se.Basic):
        try:
            expression = value._sympy_()
        except NotImplementedError:
            return None
    elif type(value) in (int, float):
        expression = sp.sympify(value)
    else:
        return None
    if not isinstance(expression, sp.Expr):
        return None
    def invalid_nonfinite(node):
        if node in (sp.nan, sp.oo, -sp.oo, sp.zoo):
            return True
        # An infinite interval endpoint is not an infinite Gibbs value. Keep
        # the full relational tree in the comparison and serialized structure.
        relational = isinstance(node, sp.core.relational.Relational)
        return any(
            invalid_nonfinite(child) for child in node.args
            if not (relational and child in (sp.oo, -sp.oo))
        )

    if invalid_nonfinite(expression):
        raise ValueError("Reference expressions must not contain nonfinite values.")
    return expression, {"text": str(expression), "structure": sp.srepr(expression)}


def compare_runtime_reference(
    check: AuditCheck,
    registry: Mapping[str, JSONValue] | None,
    runtime_references: Mapping[RuntimeKey, object] | None,
    *,
    registry_key: str | None,
    runtime_key: RuntimeKey | None,
    runtime_name: str,
    build_expected: Callable[[JSONValue], object] | None,
    expectation_basis: str,
    comparison: RuntimeComparison,
    relative_tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
) -> AuditFinding:
    """Compare one supplied loaded reference with its registry-derived expectation.

    Keys are explicit and opaque; nested tuple keys retain sublattice order.
    build_expected receives a detached copy of the selected registry model
    dictionary or alias string. It must be side-effect-free and must implement
    the caller's declared expectation_basis, including masks/normalization. Use
    the existing reference-state builder for LCRefState model entries; alias
    wrappers belong in the caller, not in generic element-name heuristics here.

    symbolic_structure compares SymPy expression trees after conversion of known
    SymEngine objects/numbers; it does not simplify, resolve aliases, or evaluate
    sampled thermodynamics. representation_normalized additionally ignores equal
    integer/float storage, commutative ordering, and reversed relational spelling,
    with a default relative numeric tolerance of 1e-8 and no absolute tolerance.
    Conditions, exponents, fallback values, and branch order remain exact.
    Setting relative_tolerance=0 restores exact normalized numeric comparisons.
    exact_text requires nonempty strings on both sides
    and does no parsing/conversion. The convention has no implicit default.

    Missing inputs/source entries are not_checked. Missing mappings/builders or
    unsupported expression types are unsupported. A missing loaded key or unequal
    supported expressions fails. Builder NotImplementedError is unsupported.
    Numeric infinite temp_bounds endpoints remain numeric for the builder;
    symbolic infinities are allowed only as direct relational endpoints, not
    Gibbs values. Other builder errors and nonfinite/non-JSON inputs propagate.
    """
    if not isinstance(check, AuditCheck):
        raise TypeError("check must be an AuditCheck.")
    for name, value in (
        ("registry", registry), ("runtime_references", runtime_references)
    ):
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"{name} must be a mapping or None (not supplied).")
    if registry_key is not None:
        _require_text(registry_key, "registry_key")
    key_evidence = None if runtime_key is None else _key_snapshot(runtime_key)
    _require_text(runtime_name, "runtime_name")
    _require_text(expectation_basis, "expectation_basis")
    if comparison not in (
        "symbolic_structure", "representation_normalized", "exact_text"
    ):
        raise ValueError(
            "comparison must be 'symbolic_structure', 'representation_normalized', "
            "or 'exact_text'."
        )
    if build_expected is not None and not callable(build_expected):
        raise TypeError("build_expected must be callable or None (unsupported).")
    relative_tolerance = _effective_relative_tolerance(comparison, relative_tolerance)
    evidence = {
        "registry_key": registry_key,
        "runtime_key": key_evidence,
        "runtime_name": runtime_name,
        "expectation_basis": expectation_basis,
        "comparison": comparison,
        "relative_tolerance": relative_tolerance, "absolute_tolerance": 0.0,
    }

    def finding(code, status, message, *, expected=None, observed=None):
        return AuditFinding(
            check, code, status, message,
            severity="error" if status == "failed" else "info",
            expected=expected, observed=observed, evidence=evidence,
        )

    if registry_key is None or runtime_key is None:
        return finding(
            "RUNTIME_MAPPING_UNSUPPORTED", "unsupported",
            "Explicit registry and runtime keys are both required for this target.",
        )
    if registry is None or runtime_references is None:
        evidence["registry_supplied"] = registry is not None
        evidence["runtime_supplied"] = runtime_references is not None
        return finding(
            "RUNTIME_INPUT_NOT_SUPPLIED", "not_checked",
            "The stored registry or loaded reference dictionary was not supplied.",
        )
    evidence["registry_entry_present"] = registry_key in registry
    if registry_key not in registry:
        return finding(
            "RUNTIME_SOURCE_ENTRY_MISSING", "not_checked",
            "The mapped registry source is missing; no expectation can be established.",
        )
    entry = _model_snapshot(registry[registry_key], "registry source")
    if not isinstance(entry, (dict, str)) or (
        isinstance(entry, str) and not entry.strip()
    ):
        return finding(
            "RUNTIME_SOURCE_ENTRY_UNSUPPORTED", "unsupported",
            "The registry source must be a model dictionary or nonempty alias string.",
        )
    evidence["source_kind"] = "alias" if isinstance(entry, str) else "models"
    if build_expected is None:
        return finding(
            "RUNTIME_BUILDER_UNSUPPORTED", "unsupported",
            "No explicit registry-to-expression builder was supplied.",
        )
    try:
        expected_value = build_expected(entry)
    except NotImplementedError:
        return finding(
            "RUNTIME_BUILDER_UNSUPPORTED", "unsupported",
            "The supplied builder does not support this registry entry.",
        )
    expected_pair = _expression_snapshot(expected_value, comparison)
    if expected_pair is None:
        evidence["unsupported_side"] = "expected"
        return finding(
            "RUNTIME_EXPRESSION_UNSUPPORTED", "unsupported",
            "The expected expression is not supported by the declared convention.",
        )
    expected_expression, expected = expected_pair
    evidence["runtime_entry_present"] = runtime_key in runtime_references
    if runtime_key not in runtime_references:
        return finding(
            "RUNTIME_ENTRY_MISSING", "failed",
            "The expected expression is missing at the explicitly mapped loaded key.",
            expected=expected,
        )
    observed_pair = _expression_snapshot(runtime_references[runtime_key], comparison)
    if observed_pair is None:
        evidence["unsupported_side"] = "observed"
        return finding(
            "RUNTIME_EXPRESSION_UNSUPPORTED", "unsupported",
            "The loaded expression is not supported by the declared convention.",
            expected=expected,
        )
    observed_expression, observed = observed_pair
    evidence["raw_structure_equal"] = expected_expression == observed_expression
    matches = _expressions_equal(
        expected_expression, observed_expression, comparison, relative_tolerance
    )
    return finding(
        "RUNTIME_REFERENCE_MATCH" if matches else "RUNTIME_REFERENCE_MISMATCH",
        "passed" if matches else "failed",
        "The reference expressions agree under the declared convention." if matches
        else "The reference expressions differ; this may indicate stale loaded data "
        "or a mapping/builder mismatch, not necessarily import-time caching.",
        expected=expected, observed=observed,
    )
