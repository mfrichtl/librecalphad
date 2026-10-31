"""Read-only direct native seed-parameter and phase-hint transfer checks.

No parameter generation, symbol resolution, wildcard/ordered-phase inheritance,
or effective pycalphad Model evaluation is performed. Fits must already be
selected for the target. Reference conventions and normalization remain explicit
caller responsibilities, not assumptions derived from a unary element.
"""

from collections.abc import Callable, Mapping
import math
from typing import TYPE_CHECKING

from libreCalphad.databases.endmember_audit import (
    AuditCheck, AuditFinding, JSONValue, _json_snapshot, _require_text,
)
from libreCalphad.databases.endmember_registry_audit import (
    _coefficient, _literal_equal,
)
from libreCalphad.databases.endmember_runtime_audit import (
    DEFAULT_RELATIVE_TOLERANCE, SymbolicComparison, _effective_relative_tolerance,
    _expression_snapshot, _expressions_equal,
)

if TYPE_CHECKING:
    from pycalphad import Database


_NATIVE_SOURCES = {
    "THETA": ("einstein", "theta"),
    "BMAGN": ("xiong", "beta"),
    "TC": ("xiong", "Tc"),
    "NT": ("xiong", "Tn"),
    "GD": ("two-state", "expression"),
}


def _result(check, evidence, code, status, message, **values):
    return AuditFinding(
        check, code, status, message,
        severity="error" if status == "failed" else "info",
        evidence=evidence, **values,
    )


def _validate(check, database, basis):
    if not isinstance(check, AuditCheck):
        raise TypeError("check must be an AuditCheck.")
    _require_text(basis, "expectation/normalization basis")
    if database is not None and (
        not isinstance(getattr(database, "phases", None), Mapping)
        or not callable(getattr(database, "search", None))
    ):
        raise TypeError("database must be a loaded pycalphad Database or None.")


def _species_names(array):
    return tuple(tuple(
        species if isinstance(species, str) else species.name
        for species in row
    ) for row in array)


def _phase(check, database, evidence):
    if database is None:
        return None, _result(
            check, evidence, "NATIVE_DATABASE_NOT_SUPPLIED", "not_checked",
            "The loaded seed database was not supplied.",
        )
    phase = database.phases.get(check.target.phase)
    if phase is None:
        return None, _result(
            check, evidence, "NATIVE_PHASE_MISSING", "failed",
            "The target phase is missing from the supplied seed.",
        )
    evidence["site_ratios"] = [float(ratio) for ratio in phase.sublattices]
    constituents = _species_names(phase.constituents)
    target = check.target.constituent_array
    if len(target) != len(constituents) or any(
        row[0] not in allowed for row, allowed in zip(target, constituents)
    ):
        return None, _result(
            check, evidence, "NATIVE_TARGET_INVALID", "failed",
            "The ordered target is not a valid constituent array for this seed phase.",
        )
    return phase, None


def _fitted(check, models, model, parameter, evidence):
    if models is not None and not isinstance(models, Mapping):
        raise TypeError("fitted_models must be a mapping or None (not supplied).")
    if models is None or model not in models:
        return None, _result(
            check, evidence, "NATIVE_FITTED_MODEL_MISSING", "not_checked",
            "The selected fitted model was not supplied; no expectation is available.",
            model=model, parameter=parameter,
        )
    if not isinstance(models[model], Mapping):
        return None, _result(
            check, evidence, "NATIVE_FITTED_MODEL_UNSUPPORTED", "unsupported",
            "The selected fitted model must be a parameter dictionary.",
            model=model, parameter=parameter,
        )
    if parameter not in models[model]:
        return None, _result(
            check, evidence, "NATIVE_FITTED_PARAMETER_MISSING", "not_checked",
            "The named fitted parameter is missing; no expectation is available.",
            model=model, parameter=parameter,
        )
    return models[model], None


def _expected_value(check, models, parameter_type, parse_expression, evidence):
    if parameter_type == "THETA" and isinstance(models, Mapping) and "debye" in models:
        return None, _result(
            check, evidence, "NATIVE_DEBYE_UNSUPPORTED", "unsupported",
            "Debye export is not supported; its theta is not an Einstein THETA.",
        )
    model, parameter = _NATIVE_SOURCES[parameter_type]
    fitted, finding = _fitted(check, models, model, parameter, evidence)
    if finding is not None:
        return None, finding
    if parameter_type != "GD":
        value = _coefficient(fitted[parameter])
        if value is None:
            return None, _result(
                check, evidence, "NATIVE_FITTED_VALUE_UNSUPPORTED", "unsupported",
                "A finite numeric named coefficient or parameter record is required.",
                model=model, parameter=parameter,
            )
        if parameter_type == "THETA":
            if value <= 0:
                raise ValueError(
                    "Einstein theta must be positive for native ln(theta)."
                )
            value = math.log(value)
        return value, None

    if parse_expression is None or not isinstance(fitted[parameter], str):
        return None, _result(
            check, evidence, "NATIVE_GD_PARSER_UNSUPPORTED", "unsupported",
            "GD requires source expression text and an explicit trusted parser.",
        )
    evidence["gd_source_text"] = fitted[parameter]
    try:
        parsed = parse_expression(fitted[parameter])
    except NotImplementedError:
        return None, _result(
            check, evidence, "NATIVE_GD_PARSER_UNSUPPORTED", "unsupported",
            "The supplied parser does not support this GD expression.",
        )
    pair = _expression_snapshot(parsed, "symbolic_structure")
    if pair is None:
        return None, _result(
            check, evidence, "NATIVE_GD_EXPRESSION_UNSUPPORTED", "unsupported",
            "The supplied parser must return a supported symbolic expression.",
        )
    expression, source_snapshot = pair
    substitutions = {}
    coefficients = {}
    for symbol in sorted(expression.free_symbols, key=str):
        name = str(symbol)
        if name in ("T", "P"):
            continue
        if name in {"variable_values", "symbols", "HM_increment", "SM_increment"}:
            return None, _result(
                check, evidence, "NATIVE_GD_METADATA_UNSUPPORTED", "unsupported",
                "GD must use named thermodynamic coefficients, not cached metadata.",
            )
        if name not in fitted:
            return None, _result(
                check, evidence, "NATIVE_FITTED_PARAMETER_MISSING", "not_checked",
                "A named GD coefficient is missing; no complete expectation exists.",
                model=model, parameter=name,
            )
        value = _coefficient(fitted[name])
        if value is None:
            return None, _result(
                check, evidence, "NATIVE_FITTED_VALUE_UNSUPPORTED", "unsupported",
                "Each named GD coefficient must have a finite numeric value.",
                model=model, parameter=name,
            )
        substitutions[symbol] = value
        coefficients[name] = value
    evidence["gd_source_expression"] = source_snapshot
    evidence["gd_named_coefficients"] = coefficients
    return expression.xreplace(substitutions), None


def compare_native_parameter(
    check: AuditCheck,
    fitted_models: Mapping[str, JSONValue] | None,
    database: "Database | None",
    *,
    parameter_type: str,
    temperature_bounds: tuple[float, float],
    normalization_basis: str,
    parse_expression: Callable[[str], object] | None = None,
    forbidden_parameter_types: tuple[str, ...] = (),
    comparison: SymbolicComparison = "representation_normalized",
    relative_tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
) -> AuditFinding:
    """Compare a direct order-zero native entry with its named fitted expectation.

    Supports THETA=ln(einstein.theta), xiong beta/Tc/Tn -> BMAGN/TC/NT, and
    two-state GD. GD parsing is caller-owned; coefficients are substituted here
    by name, never from symbols/variable_values caches. The expected parameter
    window is [lower, upper), zero elsewhere. The default comparison ignores
    numerically equal integer/float storage and commutative ordering, retaining
    branch order, masks, and symbol assumptions. Numeric expression values use
    relative_tolerance=1e-8 with no absolute tolerance; bounds, exponents, and
    fallback values remain exact. Use relative_tolerance=0 for exact normalized
    numeric values. Strict symbolic_structure remains available and always exact.
    Neither mode applies algebraic simplification or thermodynamic sampling.

    normalization_basis documents why fitted values correspond to raw seed
    parameters. No scale/site-ratio correction is guessed or applied. Only exact
    target records are checked, not effective Model contributions. Extra orders
    and duplicate records fail. Forbidden types are explicit optional absence
    assertions for this target; TC and NT are not mutually exclusive by default.
    """
    _validate(check, database, normalization_basis)
    if fitted_models is not None and not isinstance(fitted_models, Mapping):
        raise TypeError("fitted_models must be a mapping or None (not supplied).")
    if parameter_type not in _NATIVE_SOURCES:
        raise ValueError(f"parameter_type must be one of {tuple(_NATIVE_SOURCES)}.")
    if comparison not in ("symbolic_structure", "representation_normalized"):
        raise ValueError(
            "comparison must be 'symbolic_structure' or 'representation_normalized'."
        )
    relative_tolerance = _effective_relative_tolerance(comparison, relative_tolerance)
    if (
        not isinstance(temperature_bounds, (tuple, list))
        or len(temperature_bounds) != 2
    ):
        raise ValueError("temperature_bounds must contain finite lower/upper values.")
    lower, upper = temperature_bounds
    if any(type(value) not in (int, float) or not math.isfinite(value)
           for value in (lower, upper)) or lower >= upper:
        raise ValueError("temperature_bounds must be finite with lower < upper.")
    if not isinstance(forbidden_parameter_types, tuple):
        raise TypeError("forbidden_parameter_types must be a tuple of type names.")
    for name in forbidden_parameter_types:
        _require_text(name, "forbidden parameter type")
    if parameter_type in forbidden_parameter_types:
        raise ValueError("The requested parameter type cannot also be forbidden.")
    if parse_expression is not None and not callable(parse_expression):
        raise TypeError("parse_expression must be callable or None.")
    evidence = {
        "parameter_type": parameter_type, "parameter_order": 0,
        "temperature_bounds": [lower, upper],
        "normalization_basis": normalization_basis,
        "comparison": comparison, "scope": "direct_seed_records",
        "relative_tolerance": relative_tolerance, "absolute_tolerance": 0.0,
        "fitted_model": _NATIVE_SOURCES[parameter_type][0],
        "fitted_parameter": _NATIVE_SOURCES[parameter_type][1],
        "forbidden_parameter_types": list(forbidden_parameter_types),
    }
    if database is None:
        return _phase(check, database, evidence)[1]
    value, finding = _expected_value(
        check, fitted_models, parameter_type, parse_expression, evidence
    )
    if finding is not None:
        return finding
    _, finding = _phase(check, database, evidence)
    if finding is not None:
        return finding
    import sympy as sp
    from tinydb import where

    temperature = sp.Symbol("T")
    expected_expr = sp.Piecewise(
        (value, sp.And(temperature >= lower, temperature < upper)), (0, True)
    )
    _, expected = _expression_snapshot(expected_expr, "symbolic_structure")
    rows = [
        row for row in database.search(where("phase_name") == check.target.phase)
        if _species_names(row["constituent_array"]) == check.target.constituent_array
    ]
    candidates = [row for row in rows if row["parameter_type"] == parameter_type]
    forbidden = [row["parameter_type"] for row in rows
                 if row["parameter_type"] in forbidden_parameter_types]
    evidence["forbidden_types_found"] = sorted(set(forbidden))
    evidence["candidate_count"] = len(candidates)
    evidence["candidate_orders"] = [row["parameter_order"] for row in candidates]
    if forbidden:
        return _result(
            check, evidence, "NATIVE_FORBIDDEN_PARAMETER_PRESENT", "failed",
            "A caller-declared forbidden native parameter type is present.",
            expected=expected,
        )
    if not candidates:
        return _result(
            check, evidence, "NATIVE_PARAMETER_MISSING", "failed",
            "The expected direct native parameter is missing for the ordered target.",
            expected=expected,
        )
    pairs = [_expression_snapshot(row["parameter"], "symbolic_structure")
             for row in candidates]
    observed = [
        pair[1] if pair is not None else {"unsupported": True} for pair in pairs
    ]
    if any(type(row["parameter_order"]) is not int or row["parameter_order"] != 0
           for row in candidates):
        return _result(
            check, evidence, "NATIVE_PARAMETER_ORDER_CONFLICT", "failed",
            "Unexpected orders occur among direct endmember parameter records.",
            expected=expected, observed=observed,
        )
    if len(candidates) > 1:
        conflict = all(pair is not None for pair in pairs) and any(
            not _expressions_equal(pair[0], pairs[0][0], comparison, relative_tolerance)
            for pair in pairs[1:]
        )
        return _result(
            check, evidence,
            "NATIVE_PARAMETER_CONFLICT" if conflict else "NATIVE_PARAMETER_DUPLICATE",
            "failed", "Multiple direct native parameter records are ambiguous.",
            expected=expected, observed=observed,
        )
    if pairs[0] is None:
        return _result(
            check, evidence, "NATIVE_EXPRESSION_UNSUPPORTED", "unsupported",
            "The native parameter is not a supported symbolic expression.",
            expected=expected,
        )
    evidence["raw_structure_equal"] = expected_expr == pairs[0][0]
    matches = _expressions_equal(
        expected_expr, pairs[0][0], comparison, relative_tolerance
    )
    return _result(
        check, evidence,
        "NATIVE_PARAMETER_MATCH" if matches else "NATIVE_PARAMETER_MISMATCH",
        "passed" if matches else "failed",
        "The raw native parameter agrees under the declared comparison." if matches else
        "The raw native parameter differs under the declared bounds and basis.",
        expected=expected, observed=observed[0],
    )


def compare_native_phase_hint(
    check: AuditCheck,
    database: "Database | None",
    *,
    hint_name: str,
    expected: JSONValue,
    expectation_basis: str,
) -> AuditFinding:
    """Compare one explicitly named phase-wide hint without modifying it.

    Hint equality does not prove the installed model uses it as intended. Declare
    activation hints separately, e.g. the expected Xiong AFM/Weiss factor of zero.
    """
    _validate(check, database, expectation_basis)
    _require_text(hint_name, "hint_name")
    expected = _json_snapshot(expected, "expected hint")
    evidence = {"hint_name": hint_name, "expectation_basis": expectation_basis,
                "comparison": "exact_literal", "scope": "phase_wide_hint"}
    phase, finding = _phase(check, database, evidence)
    if finding is not None:
        return finding
    evidence["hint_present"] = hint_name in phase.model_hints
    if hint_name not in phase.model_hints:
        return _result(
            check, evidence, "NATIVE_PHASE_HINT_MISSING", "failed",
            "The declared phase-wide hint is missing.", expected=expected,
        )
    observed = _json_snapshot(phase.model_hints[hint_name], "observed hint")
    matches = _literal_equal(expected, observed)
    return _result(
        check, evidence,
        "NATIVE_PHASE_HINT_MATCH" if matches else "NATIVE_PHASE_HINT_MISMATCH",
        "passed" if matches else "failed",
        "The declared phase-wide hint agrees exactly." if matches else
        "The phase-wide hint differs; changing it may affect other endmembers.",
        expected=expected, observed=observed,
    )


def compare_native_magnetic_p(
    check: AuditCheck,
    fitted_models: Mapping[str, JSONValue] | None,
    database: "Database | None",
    *,
    hint_name: str,
    expectation_basis: str,
) -> AuditFinding:
    """Compare named fitted xiong.p against an explicitly selected phase hint."""
    _validate(check, database, expectation_basis)
    _require_text(hint_name, "hint_name")
    evidence = {"hint_name": hint_name, "expectation_basis": expectation_basis}
    if fitted_models is not None and not isinstance(fitted_models, Mapping):
        raise TypeError("fitted_models must be a mapping or None (not supplied).")
    if database is None:
        return _phase(check, database, evidence)[1]
    fitted, finding = _fitted(check, fitted_models, "xiong", "p", evidence)
    if finding is not None:
        return finding
    value = _coefficient(fitted["p"])
    if value is None:
        return _result(
            check, evidence, "NATIVE_FITTED_VALUE_UNSUPPORTED", "unsupported",
            "The named fitted magnetic p must have a finite numeric value.",
            model="xiong", parameter="p",
        )
    finding = compare_native_phase_hint(
        check, database, hint_name=hint_name, expected=value,
        expectation_basis=expectation_basis,
    )
    return AuditFinding(
        check, finding.code, finding.status, finding.message,
        severity=finding.severity, model="xiong", parameter="p",
        expected=finding.expected, observed=finding.observed, evidence=finding.evidence,
    )
