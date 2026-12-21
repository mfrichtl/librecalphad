"""Paired, caller-selected Cp solver comparisons; no I/O or scientific acceptance."""

from collections.abc import Callable, Mapping
from copy import deepcopy
import hashlib
import json
import math
from statistics import median
from time import perf_counter

from libreCalphad.fitting.diagnostics import build_fit_diagnostics
from libreCalphad.fitting.heat_capacity import (
    _model_snapshot, _snapshot, fit_heat_capacity_candidate,
)
from libreCalphad.fitting.persistence import fitting_software_versions


_ARMS = (
    ("nelder_mead_unscaled", "nelder-mead", False),
    ("nelder_mead_scaled", "nelder-mead", True),
    ("trf_scaled", "least-squares", True),
)


def _fingerprint(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":"),
    ).encode()).hexdigest()


def _objective_rows(rows, experimental_count):
    return _snapshot({
        "temperature": rows["temperature"].tolist(), "observed_Cp": rows["Cp"].tolist(),
        "reference": rows["reference"].tolist() if "reference" in rows
        else [None] * len(rows),
        "synthetic": [False] * experimental_count
        + [True] * (len(rows) - experimental_count),
    })


def _prepare_starts(datasets, starts, parameter_scales):
    from libreCalphad.models import heat_capacity as hc
    from libreCalphad.models._heat_capacity_numerics import _prepare_parameter_scaling

    prepared, common = {}, None
    for label, models in starts.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Start labels must be nonempty strings.")
        params, bounds, args = hc._prepare_heat_capacity_fit(datasets, models)
        if not params:
            raise ValueError(
                "Benchmark starts require an effective fitted coefficient."
            )
        scaling = _prepare_parameter_scaling(
            params, bounds, args["models"], parameter_scales,
        )
        if scaling is None:
            raise ValueError("Benchmark parameter_scales must be supplied explicitly.")
        definitions = deepcopy(models)
        physical_bounds, initial = {}, {}
        for model, name in scaling.names:
            definitions[model][name][0] = "fitted_initial_value"
            evidence = scaling.evidence["parameters"][model][name]
            physical_bounds.setdefault(model, {})[name] = evidence["physical_bounds"]
            initial.setdefault(model, {})[name] = evidence["physical_initial"]
        rows, count = hc._prepare_heat_capacity_data(datasets, models)
        scope = {
            "definitions": _model_snapshot(definitions),
            "physical_bounds": _snapshot(physical_bounds),
            "objective_rows": _objective_rows(rows, count),
        }
        if common is None:
            common = scope
        elif scope != common:
            raise ValueError(
                "Benchmark starts may change only effective fitted initial values; "
                "definitions, fixed values, bounds, and prepared rows must match."
            )
        prepared[label] = {"models": _model_snapshot(models), "initial": initial}
    return prepared, common


def _summaries(runs, starts):
    groups = []
    for label in starts:
        for arm, _, _ in _ARMS:
            selected = [run for run in runs
                        if run["start"] == label and run["arm"] == arm]
            candidates = [run["candidate"] for run in selected if run["candidate"]]
            values = [candidate["objective"]["value"] for candidate in candidates
                      if type(candidate["objective"]["value"]) in (int, float)
                      and math.isfinite(candidate["objective"]["value"])]
            comparable = (len(candidates) == len(selected) and len(candidates) >= 2
                          and all(c["numerically_valid"] for c in candidates))
            signatures = [{key: candidate[key] for key in (
                "coefficients", "objective", "predictions", "optimizer", "outcome",
            )} for candidate in candidates]
            for signature, candidate in zip(signatures, candidates):
                signature["backend_evidence"] = candidate["provenance"].get(
                    "optimizer_evidence"
                )
            groups.append({
                "start": label, "arm": arm, "attempts": len(selected),
                "outcomes": [run["outcome"] for run in selected],
                "error_count": sum(run["error"] is not None for run in selected),
                "finite_objective_min": min(values) if values else None,
                "finite_objective_max": max(values) if values else None,
                "elapsed_seconds_median": median(
                    run["elapsed_seconds"] for run in selected
                ),
                "comparable_repeats": comparable,
                "identical_numerical_results": all(
                    s == signatures[0] for s in signatures)
                if comparable else None,
            })
    return groups


def benchmark_heat_capacity_fits(
    datasets,
    starts: Mapping[str, dict],
    *,
    parameter_scales: Mapping[str, Mapping[str, float]],
    normalization_basis: str,
    repeats: int = 2,
    provenance: Mapping[str, object] | None = None,
    on_result: Callable[[dict], None] | None = None,
) -> dict:
    """Compare three fixed arms on matched models/rows, without choosing a winner.

    All starts are validated before fitting. Only effective fitted initial values
    may differ. Timings cover the candidate adapter, excluding scientific imports,
    report assembly, and callback I/O. Backend budgets are unchanged and unequal.
    Known fit/configuration exceptions are recorded, never retried; call counts
    remain unavailable when the adapter raises. Callback exceptions propagate.
    """
    if not isinstance(starts, Mapping) or not starts:
        raise ValueError("starts must be a nonempty named model mapping.")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer.")
    if not isinstance(normalization_basis, str) or not normalization_basis.strip():
        raise ValueError("normalization_basis must be a nonempty declaration.")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise TypeError("provenance must be a mapping or None.")
    if on_result is not None and not callable(on_result):
        raise TypeError("on_result must be callable or None.")
    metadata = _snapshot({} if provenance is None else provenance)
    datasets, starts, parameter_scales = deepcopy((datasets, starts, parameter_scales))
    prepared, scope = _prepare_starts(datasets, starts, parameter_scales)
    versions = fitting_software_versions()
    runs = []
    objective_description = None
    for repeat in range(repeats):
        for start_index, (label, models) in enumerate(starts.items()):
            offset = (repeat + start_index) % len(_ARMS)
            for arm, backend, scaled in (*_ARMS[offset:], *_ARMS[:offset]):
                candidate, error = None, None
                started = perf_counter()
                try:
                    candidate = fit_heat_capacity_candidate(
                        datasets, models, normalization_basis=normalization_basis,
                        optimizer_backend=backend,
                        parameter_scales=parameter_scales if scaled else None,
                        provenance={"benchmark": metadata, "start": label, "arm": arm},
                    )
                except (ValueError, TypeError, KeyError, RuntimeError, ArithmeticError,
                        AssertionError) as exc:
                    error = {"type": type(exc).__name__, "message": str(exc)}
                elapsed = perf_counter() - started
                snapshot = None if candidate is None else candidate.to_dict()
                diagnostics = None
                if snapshot is not None:
                    evidence = snapshot["provenance"]["evaluation"]
                    actual_rows = {
                        key: evidence[key] for key in scope["objective_rows"]
                    }
                    if actual_rows != scope["objective_rows"]:
                        raise RuntimeError(
                            "Candidate changed benchmark objective rows."
                        )
                    if (snapshot["provenance"]["model_configuration"]
                            != prepared[label]["models"]
                            or snapshot["provenance"]["normalization_basis"]
                            != normalization_basis):
                        raise RuntimeError("Candidate changed benchmark model/basis.")
                    description = candidate.objective.to_dict()
                    if objective_description is None:
                        objective_description = description
                    elif description != objective_description:
                        raise RuntimeError(
                            "Candidate changed benchmark objective definition."
                        )
                    diagnostics = build_fit_diagnostics(candidate)
                run = {
                    "sequence": len(runs), "start": label, "arm": arm,
                    "repeat": repeat + 1, "optimizer_backend": backend,
                    "elapsed_seconds": elapsed, "error": error,
                    "outcome": "error" if candidate is None else candidate.outcome,
                    "model_evaluations": None if candidate is None
                    else candidate.optimizer.model_evaluations,
                    "candidate": snapshot, "diagnostics": diagnostics,
                }
                runs.append(run)
                if on_result is not None:
                    on_result(deepcopy(run))
    return {
        "schema_version": "1.0", "assessment_status": "unapproved",
        "scope": "caller_selected_in_sample_cp_solver_comparison",
        "normalization_basis": normalization_basis, "provenance": metadata,
        "software_versions": versions, "starts": prepared,
        "parameter_scales": _snapshot(parameter_scales),
        "effective_physical_bounds": scope["physical_bounds"],
        "objective_rows": scope["objective_rows"],
        "objective_rows_sha256": _fingerprint(scope["objective_rows"]),
        "objective": objective_description,
        "repeats": repeats, "runs": runs, "groups": _summaries(runs, starts),
        "limitations": [
            "Caller-selected cases/models/scales, not phase-based solver selection.",
            "In-sample errors only; no physical validity, uncertainty, or acceptance.",
            "Adapter time includes preparation/prediction review, "
            "not just solver time.",
            "Serial rotating arms; no process isolation or statistical timing claim.",
            "Unchanged backend budgets are not equal model-call or runtime budgets.",
            "Error-run model calls are unavailable, not zero; no automatic retries.",
            "Synthetic targets remain separate from experimental residual summaries.",
            "No default changes, export, offsets, database, or registry updates.",
            "Cp export parity, interphase/shared-reference effects, SER: not checked.",
        ],
    }
