"""In-memory fixed candidate preparation and two-state contribution review.

No fitting, export, plugin discovery, file access, or reference-state inference.
Scientific imports occur only when preparation or evaluation is invoked.
"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
import math

from libreCalphad.fitting.candidate import CandidateFit, _require_text


def prepare_fixed_energy_models(
    candidate: CandidateFit, source_models: Mapping, *, reset_offsets: bool,
    acknowledge_nonconverged: bool = False,
) -> dict:
    """Fix all named Cp coefficients, optionally resetting affine/reference terms.

    source_models must match the original candidate definitions, not a staged or
    fitted configuration. Caches, optimizer indices/bounds, and unrelated model
    metadata are not active coefficients. Verified melt A/B/C come from the
    candidate. Original inputs remain unchanged.
    This prepares models only: it neither assembles total Gibbs energy nor enables
    currently unsupported trial/export models. Configuration bounds stay numeric.
    """
    import sympy as sp

    from libreCalphad.fitting.heat_capacity import (
        _COEFFICIENT_NAMES, _model_snapshot,
    )
    from libreCalphad.models import heat_capacity as hc
    from libreCalphad.models._twostate import _bind_twostate_expression

    if not isinstance(candidate, CandidateFit):
        raise TypeError("candidate must be a CandidateFit.")
    if type(reset_offsets) is not bool or type(acknowledge_nonconverged) is not bool:
        raise TypeError("reset_offsets and acknowledge_nonconverged must be boolean.")
    if not candidate.numerically_valid:
        raise ValueError("A numerically valid candidate is required for preparation.")
    if candidate.outcome == "not_converged" and not acknowledge_nonconverged:
        raise ValueError("Non-converged candidate requires explicit acknowledgment.")
    snapshot = candidate.to_dict()
    if not isinstance(source_models, Mapping) or not source_models:
        raise ValueError("Nonempty original source model definitions are required.")
    if any(not isinstance(definition, Mapping) for definition in source_models.values()):
        raise ValueError("Each source model definition must be a mapping.")
    if _model_snapshot(source_models) != snapshot["provenance"].get(
        "model_configuration"
    ):
        raise ValueError("Source model definitions do not match the candidate inputs.")
    basis = snapshot["provenance"].get("normalization_basis")
    _require_text(basis, "candidate normalization_basis")
    coefficients = snapshot["coefficients"]
    if set(source_models) != set(coefficients):
        raise ValueError("Candidate named coefficients do not cover the model definitions.")
    if "melt" in source_models:
        hc._melt_inputs(source_models, fitting=True)
    models = {}
    for model, definition in source_models.items():
        if model == "two-state" or model.startswith("symbolic"):
            expression = sp.sympify(definition.get("expression"))
            if not isinstance(expression, sp.Expr):
                raise ValueError(f"{model} requires a scalar symbolic expression.")
            symbols = expression.free_symbols
            if any(str(symbol) == "P" for symbol in symbols):
                raise ValueError(f"{model} does not support pressure dependence.")
            names = [str(symbol) for symbol in symbols if str(symbol) != "T"]
            if len(names) != len(set(names)):
                raise ValueError(f"{model} coefficient names must identify unique symbols.")
        elif model == "melt":
            names = _COEFFICIENT_NAMES[model]
        elif model in _COEFFICIENT_NAMES:
            names = [name for name in _COEFFICIENT_NAMES[model] if name in definition]
        else:
            raise NotImplementedError(f"Unknown Cp model {model!r}; nothing was dropped.")
        if set(names) != set(coefficients[model]) or (
            model != "melt" and any(name not in definition for name in names)
        ):
            raise ValueError(f"Candidate named coefficients do not cover {model} definitions.")
        fixed = {name: [value, "fix"] for name, value in coefficients[model].items()}
        if model == "debye_quadrature":
            _, fixed["order"] = hc.quadrature_block(source_models)
            hc.quadrature_block({model: fixed})
        for key in ("expression", "temp_bounds"):
            if key in definition:
                fixed[key] = deepcopy(definition[key])
        if model == "two-state":
            _bind_twostate_expression(fixed["expression"],
                                     coefficients=coefficients[model])
        if model == "offset":
            if any(a in fixed and b in fixed for a, b in (
                ("HM", "enthalpy"), ("SM", "entropy"),
            )):
                raise ValueError("Ambiguous duplicate offset aliases in candidate.")
            for name in ("HM_increment", "SM_increment"):
                if name in definition:
                    value = definition[name]
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError(f"offset.{name} must be a finite scalar.")
                    fixed[name] = value
        models[model] = fixed
    if "melt" in models:
        hc._derive_melt_continuation(models)
    resets = []
    if reset_offsets:
        offset = models.get("offset", {})
        for name in ("HM", "SM", "enthalpy", "entropy", "HM_increment", "SM_increment"):
            if name not in offset:
                continue
            old = offset[name]
            cached = name in ("HM_increment", "SM_increment")
            resets.append({"model": "offset", "name": name,
                           "previous": old if cached else old[0], "value": 0.})
            offset[name] = 0. if cached else [0., "fix"]
    return {
        "scope": "fixed_energy_input_models_not_total_Gibbs_or_export",
        "models": models, "offset_resets": resets,
        "candidate_outcome": candidate.outcome, "normalization_basis": basis,
        "acknowledge_nonconverged": acknowledge_nonconverged,
        "assessment_status": "unapproved",
    }


def evaluate_twostate_baseline(
    temperatures: Sequence[float], *, expression, coefficients: Mapping,
    normalization_basis: str,
) -> dict:
    """Evaluate only the fixed equal-degeneracy two-state G/H/S/Cp contribution.

    expression is the Gibbs difference, not Cp. Temperatures must be a nonempty
    positive finite 1D sequence. No masks, melt replacement, offsets, basis
    conversion, or T=0 limit is inferred. Nonfinite/undefined evaluations fail;
    Cp is differentiated from Gibbs, never passed through legacy nan_to_num.
    Inputs are trusted symbolic expressions; returned evidence is strict JSON.
    """
    import numpy as np
    import sympy as sp

    from libreCalphad.models import energy as en
    from libreCalphad.models._twostate import _twostate_expression

    _require_text(normalization_basis, "normalization_basis")
    raw = np.asarray(temperatures)
    if (raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iuf"
        or any(isinstance(t, (bool, np.bool_)) for t in temperatures)):
        raise ValueError("Temperatures must be a nonempty positive finite numeric 1D sequence.")
    ts = np.asarray(temperatures, dtype=float)
    if not np.all(np.isfinite(ts)) or np.any(ts <= 0):
        raise ValueError("Temperatures must be strictly positive and finite; T=0 is unsupported.")
    if not isinstance(coefficients, Mapping):
        raise TypeError("coefficients must be a named scalar mapping.")
    parsed = sp.sympify(expression)
    if not isinstance(parsed, sp.Expr):
        raise ValueError("Two-state evaluation requires a scalar symbolic expression.")
    gibbs = en._twostate_gibbs(None, expression=parsed,
                               coefficients=coefficients, ret_expr=True)
    temperature = en.T
    entropy = -gibbs.diff(temperature)
    expressions = {"GM": gibbs, "HM": gibbs + temperature*entropy,
                   "SM": entropy, "CPM": -temperature*gibbs.diff(temperature, 2)}
    result = {}
    for output, expr in expressions.items():
        values = []
        for t in ts:
            try:
                value = float(expr.subs(temperature, float(t)))
            except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
                raise ValueError(f"Undefined two-state {output} at T={t:g} K.") from exc
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite two-state {output} at T={t:g} K.")
            values.append(value)
        result[output] = values
    _, symbols = _twostate_expression(expression)
    return {
        "scope": "two_state_contribution_only_not_total_phase_thermodynamics",
        "expression": str(expression),
        "coefficients": {str(s): float(coefficients[str(s)]) for s in
                         sorted(symbols, key=str)},
        "temperature": ts.tolist(), "properties": result,
        "normalization_basis": normalization_basis,
        "units": {"GM": "J/mol", "HM": "J/mol", "SM": "J/(mol K)",
                  "CPM": "J/(mol K)"},
        "gas_constant": en.R, "degeneracy": "equal",
        "assessment_status": "unapproved",
    }
