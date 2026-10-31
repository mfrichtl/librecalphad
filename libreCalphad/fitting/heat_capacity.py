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


def fit_heat_capacity_candidate(
    datasets: Sequence[dict[str, object]] | pd.DataFrame,
    models: dict[str, dict[str, object]],
    *,
    normalization_basis: str,
    provenance: Mapping[str, object] | None = None,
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
    """
    import numpy as np
    import pandas as pd

    from libreCalphad.models import heat_capacity as hc

    _require_text(normalization_basis, "normalization_basis")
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
    result, fitted = hc.fit_heat_capacity(fit_data, fit_models, verbose=False)
    coefficients = _named_coefficients(fitted)
    optimized = not np.isscalar(result)
    if optimized:
        diagnostics = OptimizerDiagnostics(
            performed=True, success=bool(result.success),
            status=None if result.get("status") is None else int(result.status),
            message=str(result.message), method="Nelder-Mead",
            iterations=None if result.get("nit") is None else int(result.nit),
            evaluations=None if result.get("nfev") is None else int(result.nfev),
        )
        objective_value = float(result.fun)
        optimizer_settings = {
            "method": "nelder-mead",
            "options": {"adaptive": False, "maxiter": len(result.x) * 200},
        }
    else:
        diagnostics = OptimizerDiagnostics(
            performed=False, success=None, status=None,
            message="All parameters fixed; no optimization performed.",
            method=None, iterations=0, evaluations=1,
        )
        objective_value = float(result)
        optimizer_settings = None

    temperatures = rows["temperature"].to_numpy()
    observations = rows["Cp"].to_numpy()
    predictions = []
    recomputed_objective = None
    evaluation_status = "not_evaluated_nonfinite_coefficients"
    if all(math.isfinite(value) for values in coefficients.values()
           for value in values.values()):
        fixed_models = deepcopy(fitted)
        for model in fixed_models:
            if "symbolic" in model:
                # The legacy evaluator's symbol ordering can depend on expression
                # representation. Keep the original representation for parity.
                fixed_models[model]["expression"] = deepcopy(
                    models[model]["expression"]
                )
        if "two-state" in fixed_models:
            import sympy as sp

            fixed_models["two-state"]["expression"] = sp.parse_expr(
                fitted["two-state"]["expression"]
            )
        for model, values in coefficients.items():
            for name in values:
                # Read the returned named value; do not reconstruct it from x or a
                # symbolic variable_values cache. Preserve dictionary operand order.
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
        objective_value=objective_value, optimizer=diagnostics,
        predictions=predictions,
        provenance={
            "caller": caller_metadata, "normalization_basis": normalization_basis,
            "backend": "libreCalphad.models.heat_capacity.fit_heat_capacity",
            "model_configuration": model_configuration,
            "fitted_model_configuration": _model_snapshot(fitted),
            "input_data": input_data, "evaluation": evaluation,
            "optimizer_settings": optimizer_settings,
        },
    )
