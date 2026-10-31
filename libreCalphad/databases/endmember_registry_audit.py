"""Read-only fitted-model/stored-registry comparison adapters.

Callers select the fitted endmember's model dictionary, declare each AuditCheck,
and supply its registry key. No key, species, stable phase, or check scope is
inferred. These comparisons establish data transfer only, not export support or
thermodynamic equivalence.
"""

from collections.abc import Mapping
import math
from typing import Literal

from libreCalphad.databases.endmember_audit import (
    AuditCheck,
    AuditFinding,
    JSONValue,
    _json_snapshot,
    _require_text,
)
from libreCalphad.databases.endmember_audit_values import _model_snapshot


def _validate_inputs(check, registry, registry_key):
    if not isinstance(check, AuditCheck):
        raise TypeError("check must be an AuditCheck.")
    if registry is not None and not isinstance(registry, Mapping):
        raise TypeError("registry must be a mapping or None (not supplied).")
    if registry_key is not None:
        _require_text(registry_key, "registry_key")


def _result(check, code, status, message, evidence, **values):
    return AuditFinding(
        check, code, status, message,
        severity="error" if status == "failed" else "info",
        evidence=evidence, **values,
    )


def _registry_entry(check, registry, registry_key, evidence, **labels):
    if registry_key is None:
        return None, _result(
            check, "REGISTRY_MAPPING_UNSUPPORTED", "unsupported",
            "No explicit registry key mapping was supplied for this target.",
            evidence, **labels,
        )
    if registry is None:
        return None, _result(
            check, "REGISTRY_INPUT_NOT_SUPPLIED", "not_checked",
            "The stored registry was not supplied.", evidence, **labels,
        )
    evidence["registry_entry_present"] = registry_key in registry
    if registry_key not in registry:
        return None, _result(
            check, "REGISTRY_ENTRY_MISSING", "failed",
            "The explicitly mapped registry entry is missing.", evidence, **labels,
        )
    return registry[registry_key], None


def _model_pair(check, fitted_models, registry, registry_key, model, parameter=None):
    _validate_inputs(check, registry, registry_key)
    _require_text(model, "model")
    if fitted_models is not None and not isinstance(fitted_models, Mapping):
        raise TypeError("fitted_models must be a mapping or None (not supplied).")
    evidence = {"registry_key": registry_key}
    labels = {"model": model, "parameter": parameter}
    if registry_key is None or fitted_models is None:
        if registry_key is None:
            _, finding = _registry_entry(
                check, registry, registry_key, evidence, **labels
            )
            return finding
        return _result(
            check, "FITTED_INPUT_NOT_SUPPLIED", "not_checked",
            "The fitted endmember model dictionary was not supplied.",
            evidence, **labels,
        )
    evidence["fitted_model_present"] = model in fitted_models
    if model not in fitted_models:
        return _result(
            check, "FITTED_MODEL_MISSING", "not_checked",
            "The requested model is absent from the supplied fit; no expectation "
            "can be established.", evidence, **labels,
        )
    fitted = fitted_models[model]
    if not isinstance(fitted, Mapping):
        return _result(
            check, "FITTED_MODEL_UNSUPPORTED", "unsupported",
            "The requested fitted model is not a parameter dictionary.",
            evidence, expected={"type": "mapping"},
            observed={"type": type(fitted).__name__}, **labels,
        )
    if parameter is not None and parameter not in fitted:
        evidence["fitted_parameter_present"] = False
        return _result(
            check, "FITTED_PARAMETER_MISSING", "not_checked",
            "The named fitted parameter is missing; no expectation can be established.",
            evidence, **labels,
        )
    entry, finding = _registry_entry(check, registry, registry_key, evidence, **labels)
    if finding is not None:
        return finding
    if not isinstance(entry, Mapping):
        return _result(
            check, "REGISTRY_MODEL_ENTRY_INVALID", "failed",
            "The mapped registry entry must be a model dictionary, not an alias "
            "or another value.", evidence, expected={"type": "mapping"},
            observed={"type": type(entry).__name__}, **labels,
        )
    evidence["registry_model_present"] = model in entry
    if model not in entry:
        return _result(
            check, "REGISTRY_MODEL_MISSING", "failed",
            "The fitted model is missing from the mapped registry entry.",
            evidence, expected=True, observed=False, **labels,
        )
    stored = entry[model]
    if not isinstance(stored, Mapping):
        return _result(
            check, "REGISTRY_MODEL_INVALID", "failed",
            "The stored model must be a parameter dictionary.", evidence,
            expected={"type": "mapping"},
            observed={"type": type(stored).__name__}, **labels,
        )
    return fitted, stored, evidence


def compare_registry_model(
    check: AuditCheck,
    fitted_models: Mapping[str, JSONValue] | None,
    registry: Mapping[str, JSONValue] | None,
    *,
    registry_key: str | None,
    model: str,
) -> AuditFinding:
    """Check model presence/shape only, not its coefficients or exportability.

    fitted_models is the already-selected endmember dictionary, not the outer
    element/phase fit artifact. None inputs mean unavailable; empty mappings mean
    available but empty. registry_key=None explicitly records unsupported mapping.
    """
    pair = _model_pair(check, fitted_models, registry, registry_key, model)
    if isinstance(pair, AuditFinding):
        return pair
    _, _, evidence = pair
    return _result(
        check, "REGISTRY_MODEL_PRESENT", "passed",
        "The requested fitted model is present as a stored parameter dictionary; "
        "its contents have not been compared by this check.", evidence,
        model=model, expected=True, observed=True,
    )


def _coefficient(value):
    # Fitting flags, bounds, optimizer indices, and cached arrays are not values.
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if type(value) not in (int, float):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(
            "coefficient must be finite; convert nonfinite data explicitly."
        )
    return value


def _literal_equal(expected, observed):
    """JSON comparison that does not conflate booleans with numeric values."""
    if type(expected) in (int, float) and type(observed) in (int, float):
        return expected == observed
    if type(expected) is not type(observed):
        return False
    if isinstance(expected, dict):
        return expected.keys() == observed.keys() and all(
            _literal_equal(value, observed[key]) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(expected) == len(observed) and all(
            _literal_equal(left, right) for left, right in zip(expected, observed)
        )
    return expected == observed


def _literal_parameter(value, parameter, name, *, for_report=False):
    if parameter == "temp_bounds":
        return _model_snapshot(
            {"temp_bounds": value}, name, for_report=for_report
        )["temp_bounds"]
    return _json_snapshot(value, name)


def compare_registry_parameter(
    check: AuditCheck,
    fitted_models: Mapping[str, JSONValue] | None,
    registry: Mapping[str, JSONValue] | None,
    *,
    registry_key: str | None,
    model: str,
    parameter: str,
    value_kind: Literal["coefficient", "literal"] = "coefficient",
) -> AuditFinding:
    """Compare one explicitly named value exactly, with no acceptance tolerance.

    coefficient compares a finite Python int/float, either directly or at index 0
    of a fit parameter record. literal compares JSON values (e.g. expression text
    or temp_bounds) without symbolic algebra, unit conversion, or normalization.
    Numeric infinite temp_bounds endpoints compare by sign and are explicitly
    tagged in report evidence, not converted into finite cutoffs or strings.
    Scientific objects require explicit conversion before calling this adapter.
    """
    _require_text(parameter, "parameter")
    if value_kind not in ("coefficient", "literal"):
        raise ValueError("value_kind must be 'coefficient' or 'literal'.")
    if value_kind == "coefficient" and parameter in {"expression", "temp_bounds"}:
        raise ValueError("Use value_kind='literal' for expression or temp_bounds.")
    if value_kind == "coefficient" and parameter in {
        "variable_values", "symbols", "Cp_fits.x", "Cp_fits.RSE",
        "HM_increment", "SM_increment",
    }:
        raise ValueError(
            "Select a named thermodynamic coefficient, not cached metadata."
        )
    pair = _model_pair(
        check, fitted_models, registry, registry_key, model, parameter
    )
    if isinstance(pair, AuditFinding):
        return pair
    fitted, stored, evidence = pair
    evidence.update({
        "comparison": "exact", "value_kind": value_kind,
        "fitted_parameter_present": parameter in fitted,
        "registry_parameter_present": parameter in stored,
    })
    labels = {"model": model, "parameter": parameter}
    expected = (
        _coefficient(fitted[parameter]) if value_kind == "coefficient"
        else _literal_parameter(fitted[parameter], parameter, "fitted parameter")
    )
    if value_kind == "coefficient" and expected is None:
        return _result(
            check, "FITTED_PARAMETER_UNSUPPORTED", "unsupported",
            "The fitted coefficient must be numeric or a nonempty parameter "
            "record beginning with a number.", evidence, **labels,
        )
    expected_report = (
        _literal_parameter(expected, parameter, "fitted parameter", for_report=True)
        if value_kind == "literal" else expected
    )
    if parameter not in stored:
        return _result(
            check, "REGISTRY_PARAMETER_MISSING", "failed",
            "The named fitted parameter is missing from the stored model.",
            evidence, expected=expected_report, **labels,
        )
    observed = (
        _coefficient(stored[parameter]) if value_kind == "coefficient"
        else _literal_parameter(stored[parameter], parameter, "stored parameter")
    )
    if value_kind == "coefficient" and observed is None:
        return _result(
            check, "REGISTRY_PARAMETER_INVALID", "failed",
            "The stored coefficient is not a numeric value or parameter record.",
            evidence, expected=expected,
            observed=_model_snapshot(
                stored[parameter], "stored parameter", for_report=True
            ), **labels,
        )
    matches = _literal_equal(expected, observed)
    if value_kind == "literal":
        observed = _literal_parameter(
            observed, parameter, "stored parameter", for_report=True
        )
    return _result(
        check, "REGISTRY_PARAMETER_MATCH" if matches else "REGISTRY_PARAMETER_MISMATCH",
        "passed" if matches else "failed",
        "The named values agree exactly." if matches else "The named values differ.",
        evidence, expected=expected_report, observed=observed, **labels,
    )


def compare_registry_alias(
    check: AuditCheck,
    registry: Mapping[str, JSONValue] | None,
    *,
    registry_key: str | None,
    expected_alias: str,
) -> AuditFinding:
    """Compare an explicitly supplied symbol alias; do not resolve its expression.

    No element-to-GHSER or stable-phase convention is inferred. A passing alias
    check does not prove that the referenced symbol exists or has the right value.
    """
    _validate_inputs(check, registry, registry_key)
    _require_text(expected_alias, "expected_alias")
    evidence = {"registry_key": registry_key, "comparison": "exact_alias"}
    entry, finding = _registry_entry(
        check, registry, registry_key, evidence, expected=expected_alias
    )
    if finding is not None:
        return finding
    observed = _model_snapshot(entry, "stored alias", for_report=True)
    matches = isinstance(observed, str) and observed == expected_alias
    return _result(
        check, "REGISTRY_ALIAS_MATCH" if matches else "REGISTRY_ALIAS_MISMATCH",
        "passed" if matches else "failed",
        "The stored symbol alias agrees exactly." if matches else
        "The stored entry does not equal the expected symbol alias.",
        evidence, expected=expected_alias, observed=observed,
    )
