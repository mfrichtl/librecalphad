"""Fit-only adapter for the existing heat-capacity fitter; no export or I/O."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import math
from numbers import Real
from typing import TYPE_CHECKING

from libreCalphad.fitting.candidate import (
    CandidateFit,
    FitObjective,
    OptimizerDiagnostics,
    _number_snapshot,
    _require_text,
)

if TYPE_CHECKING:
    import pandas as pd


_COEFFICIENT_NAMES = {
    "einstein": ("theta",),
    "debye": ("theta",),
    "holzapfel": ("theta",),
    "xiong": ("beta", "p", "Tc", "Tn"),
    "bcm": ("beta_1", "beta_2", "tau", "gamma", "T_melt"),
    "linear": ("alpha", "T_melt"),
    "melt": (
        "T_melt", "liquid_Cp", "a", "b", "c", "solid_enthalpy", "solid_entropy",
    ),
    "offset": ("HM", "SM", "enthalpy", "entropy"),
}


def _snapshot(value, location="input", ancestors=()):
    """Explicitly convert numerical input/provenance without losing infinities."""
    import numpy as np

    if isinstance(value, np.floating):
        return _number_snapshot(float(value))
    if isinstance(value, np.ndarray):
        if id(value) in ancestors:
            raise ValueError(f"{location} must not contain cycles.")
        return _snapshot(value.tolist(), location, (*ancestors, id(value)))
    if isinstance(value, np.generic):
        return _snapshot(value.tolist(), location, ancestors)
    if value is None or type(value) in (str, bool):
        return value
    if type(value) in (int, float):
        return _number_snapshot(value)
    if isinstance(value, (Mapping, list, tuple)):
        if id(value) in ancestors:
            raise ValueError(f"{location} must not contain cycles.")
        ancestors = (*ancestors, id(value))
        if isinstance(value, Mapping):
            result = {}
            for key, child in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"{location} keys must be strings.")
                result[key] = _snapshot(child, f"{location}.{key}", ancestors)
            return result
        return [
            _snapshot(child, f"{location}[{index}]", ancestors)
            for index, child in enumerate(value)
        ]
    raise TypeError(f"{location} contains an unsupported {type(value).__name__} value.")


def _model_snapshot(models):
    import symengine as se
    import sympy as sp

    snapshot = deepcopy(models)
    for values in snapshot.values():
        if isinstance(values.get("expression"), (se.Basic, sp.Basic)):
            values["expression"] = str(values["expression"])
    return _snapshot(snapshot, "models")


def _named_coefficients(models):
    """Select named values, never cached vectors, indices, or variable_values."""
    import sympy as sp

    result = {}
    for model, values in models.items():
        if "symbolic" in model or model == "two-state":
            names = sorted(
                str(symbol) for symbol in sp.sympify(values["expression"]).free_symbols
                if str(symbol) not in ("T", "P")
            )
        else:
            names = _COEFFICIENT_NAMES[model]
        result[model] = {}
        for name in names:
            if name not in values:
                continue
            value = values[name][0]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{model}.{name} must be a scalar numeric coefficient.")
            result[model][name] = float(value)
    return result


def snapshot_heat_capacity_models(models):
    """Capture model definitions in the same JSON form used by fit candidates."""
    return _model_snapshot(models)


def named_heat_capacity_coefficients(models):
    """Extract initial named scalars from a Cp model definition, ignoring caches."""
    return _named_coefficients(models)


def fit_heat_capacity_candidate(
    datasets: Sequence[dict[str, object]] | pd.DataFrame,
    models: dict[str, dict[str, object]],
    *,
    normalization_basis: str,
    provenance: Mapping[str, object] | None = None,
    optimizer_backend: str = "nelder-mead",
    parameter_scales: Mapping[str, Mapping[str, float]] | None = None,
) -> CandidateFit:
    """Fit selected CPM data without writing, exporting, or accepting the result.

    Dataset selection belongs to the caller. The numerical objective, optimizer
    defaults, masking, and synthetic melt targets are inherited unchanged from
    models.heat_capacity.fit_heat_capacity. Predictions cover those exact objective
    rows (including synthetic targets), not an independent validation grid.

    Caller metadata is stored under provenance['caller']; generated evidence cannot
    be overwritten by it. Normalization is declared, not inferred or converted.
    Scientific imports are deferred until invocation. Backend exceptions propagate;
    returned unsuccessful/nonfinite numerical results remain unapproved candidates.
    optimizer_backend="nelder-mead" is the unchanged default; "least-squares" uses
    bounded TRF and rejects invalid residual evaluations. Selection is explicit,
    never inferred from a phase name or data characteristics.
    parameter_scales optionally supplies a positive finite scale for every effective
    fitted coefficient by model/name. Returned coefficients remain in physical units.
    Symbolic Cp fitting and predictions bind coefficients by name, never cache or
    free-symbol position. Pressure-dependent symbolic Cp is unsupported.
    Two-state Gibbs-difference expressions likewise bind their named coefficients.
    """
    import pandas as pd

    from libreCalphad.models import heat_capacity as hc

    _require_text(normalization_basis, "normalization_basis")
    hc._validate_heat_capacity_backend(optimizer_backend)
    if provenance is not None and not isinstance(provenance, Mapping):
        raise TypeError("provenance must be a mapping with string keys or None.")
    caller_metadata = _snapshot({} if provenance is None else provenance, "provenance")
    fit_data, fit_models = deepcopy(datasets), deepcopy(models)
    model_configuration = _model_snapshot(fit_models)
    if isinstance(fit_data, pd.DataFrame):
        input_data = {"format": "dataframe", "rows": fit_data.to_dict(orient="records")}
    else:
        input_data = {"format": "espei_cpm", "datasets": fit_data}
    input_data = _snapshot(input_data, "input_data")
    # Use the initial configuration: preprocessing uses the INITIAL melting cutoff,
    # even when T_melt is subsequently optimized.
    rows, experimental_count = hc._prepare_heat_capacity_data(fit_data, fit_models)
    result, fitted = hc._fit_heat_capacity_result(
        fit_data, fit_models, optimizer_backend=optimizer_backend,
        parameter_scales=parameter_scales,
    )
    coefficients = _named_coefficients(fitted)
    diagnostics = OptimizerDiagnostics(**result.diagnostics)

    temperatures = rows["temperature"].to_numpy()
    observations = rows["Cp"].to_numpy()
    predictions = []
    recomputed_objective = None
    evaluation_status = "not_evaluated_nonfinite_coefficients"
    if all(math.isfinite(value) for values in coefficients.values()
           for value in values.values()):
        fixed_models = deepcopy(fitted)
        for model, values in coefficients.items():
            for name in values:
                # Read the returned named value; do not reconstruct it from x or a
                # symbolic variable_values cache.
                fixed_models[model][name] = [fitted[model][name][0], "fix"]
        predictions = hc._evaluate_heat_capacity([], {
            "temperature_array": temperatures, "Cp_array": observations,
            "models": fixed_models,
        }).tolist()
        recomputed_objective = _number_snapshot(float(hc._calc_RSE(
            predictions, observations, []
        )))
        evaluation_status = "evaluated"

    evaluation = {
        "scope": "legacy_objective_rows",
        "status": evaluation_status,
        "temperature": _snapshot(temperatures),
        "observed_Cp": _snapshot(observations),
        "reference": _snapshot(rows["reference"].tolist())
        if "reference" in rows else [None] * len(rows),
        "synthetic": [False] * experimental_count
        + [True] * (len(rows) - experimental_count),
        "retained_experimental_points": experimental_count,
        "synthetic_points": len(rows) - experimental_count,
        "recomputed_objective": recomputed_objective,
        "model_evaluations": 1 if evaluation_status == "evaluated" else 0,
    }
    return CandidateFit(
        coefficients=coefficients,
        objective=FitObjective(
            name="relative_residual_norm", units="dimensionless",
            definition=(
                "sqrt(sum(((predicted-observed)/observed)**2)) over nonzero "
                "observations; matching observed/predicted zeros contribute zero; "
                "a nonzero prediction at an observed zero or nonfinite prediction/"
                "observation gives Infinity. Equal point weights. Rows sorted by "
                "temperature; with melt, retain observations <= initial T_melt and "
                "append legacy synthetic targets, including the duplicated final row."
            ),
        ),
        objective_value=result.objective_value, optimizer=diagnostics,
        predictions=predictions,
        provenance={
            "caller": caller_metadata, "normalization_basis": normalization_basis,
            "backend": "libreCalphad.models.heat_capacity.fit_heat_capacity",
            "gas_constant_J_per_mol_K": hc.R,
            **({"xiong_convention": hc._XIONG_CONVENTION} if "xiong" in fit_models else {}),
            "optimizer_backend": optimizer_backend,
            "model_configuration": model_configuration,
            "fitted_model_configuration": _model_snapshot(fitted),
            "input_data": input_data, "evaluation": evaluation,
            "optimizer_settings": result.settings,
            **({"parameter_scaling": _snapshot(result.parameter_scaling)}
               if result.parameter_scaling is not None else {}),
            **({"optimizer_evidence": _snapshot(result.backend_evidence)}
               if result.backend_evidence is not None else {}),
        },
    )
