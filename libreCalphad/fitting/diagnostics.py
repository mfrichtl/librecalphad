"""Descriptive Cp fit diagnostics from saved evaluation evidence, never approval."""

from collections.abc import Sequence
import math
from statistics import median

from libreCalphad.fitting.candidate import CandidateFit, _number_snapshot


DEFAULT_TEMPERATURE_BREAKS = (100.0, 300.0, 1000.0, 2000.0)


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_options(temperature_breaks, bound_proximity_fraction):
    if not isinstance(temperature_breaks, (list, tuple)) or any(
        not _finite(value) for value in temperature_breaks
    ):
        raise ValueError(
            "temperature_breaks must be a finite increasing list or tuple."
        )
    if any(a >= b for a, b in zip(temperature_breaks, temperature_breaks[1:])):
        raise ValueError("temperature_breaks must be strictly increasing.")
    if not _finite(bound_proximity_fraction) or not (
        0 <= bound_proximity_fraction <= 0.5
    ):
        raise ValueError(
            "bound_proximity_fraction must be finite and between 0 and 0.5."
        )


def _error_statistics(values):
    """Unweighted descriptive errors; scaled RMSE avoids unnecessary overflow."""
    if not values:
        return None
    n = len(values)
    absolute = [abs(value) for value in values]
    scale = max(absolute)
    return {
        "bias": _number_snapshot(sum(value / n for value in values)),
        "mae": _number_snapshot(sum(value / n for value in absolute)),
        "rmse": _number_snapshot(
            scale * math.sqrt(sum((value / scale)**2 for value in values) / n)
            if scale else 0.0
        ),
        "median_absolute_error": _number_snapshot(median(absolute)),
        "max_absolute_error": max(absolute),
    }


def _summary(points):
    errors = [p["residual"] for p in points if _finite(p["residual"])]
    relative = [p["relative_residual"] for p in points
                if _finite(p["relative_residual"])]
    contributions = [p["objective_contribution"] for p in points]
    nonzero_count = sum(_finite(p["observed"]) and p["observed"] != 0 for p in points)
    if any(value is not None and not _finite(value) for value in contributions):
        squared = float("inf")
    elif not contributions or any(value is None for value in contributions):
        squared = None
    else:
        squared = sum(contributions)
    return {
        "status": "unavailable" if not errors else (
            "available" if len(errors) == len(points) and len(relative) == nonzero_count
            else "partial"
        ),
        "point_count": len(points),
        "finite_pair_count": sum(p["finite_pair"] for p in points),
        "absolute_error_count": len(errors),
        "relative_error_count": len(relative),
        "nonfinite_temperature_count": sum(
            not _finite(p["temperature"]) for p in points
        ),
        "zero_observation_count": sum(
            _finite(p["observed"]) and p["observed"] == 0 for p in points
        ),
        "zero_match_count": sum(p["zero_constraint"] == "matched" for p in points),
        "zero_violation_count": sum(p["zero_constraint"] == "violated" for p in points),
        "absolute": _error_statistics(errors),
        "relative": _error_statistics(relative),
        "relative_sum_squares": None if squared is None else _number_snapshot(squared),
        "relative_residual_norm": None if squared is None else _number_snapshot(
            math.sqrt(squared)
        ),
    }


def _points(candidate, snapshot):
    evaluation = snapshot["provenance"].get("evaluation")
    if not isinstance(evaluation, dict) or evaluation.get("scope") != (
        "legacy_objective_rows"
    ):
        return [], "Aligned legacy objective-row evidence was not supplied."
    fields = [evaluation.get(name) for name in (
        "temperature", "observed_Cp", "synthetic"
    )]
    if any(not isinstance(value, list) for value in fields):
        return [], "Objective temperatures, observations, and synthetic masks required."
    temperatures, observations, synthetic = fields
    count = len(temperatures)
    references = evaluation.get("reference", [None] * count)
    if (
        len(observations) != count or len(synthetic) != count
        or not isinstance(references, list) or len(references) != count
        or any(type(value) is not bool for value in synthetic)
    ):
        return [], "Objective-row evidence is misaligned or has invalid labels/masks."
    # DataFrames without references acquire NaN labels when melt rows are appended.
    # Labels are metadata, not numeric fit evidence; retain them as unknown groups.
    references = [value if isinstance(value, str) else None for value in references]
    predictions = candidate.predictions
    if len(predictions) not in (0, count):
        return [], "Prediction count does not match objective-row evidence."
    result = []
    for index, (temperature, observed, label, fake) in enumerate(zip(
        temperatures, observations, references, synthetic
    )):
        predicted = predictions[index] if predictions else None
        pair = _finite(observed) and _finite(predicted)
        residual = predicted - observed if pair else None
        relative = residual / observed if pair and observed != 0 else None
        zero = "not_applicable"
        if _finite(observed) and observed == 0:
            zero = "unavailable" if not pair else (
                "matched" if predicted == 0 else "violated"
            )
        contribution = None
        if pair:
            contribution = (
                (0.0 if predicted == 0 else float("inf")) if observed == 0
                else relative * relative
            )
        result.append({
            "index": index, "temperature": temperature, "reference": label,
            "synthetic": fake, "observed": observed,
            "predicted": None if predicted is None else _number_snapshot(predicted),
            "finite_pair": pair,
            "residual": None if residual is None else _number_snapshot(residual),
            "relative_residual": None if relative is None else (
                _number_snapshot(relative)
            ),
            "zero_constraint": zero,
            "objective_contribution": contribution,
        })
    return result, None if result else "No objective rows were supplied."


def _mode(instruction):
    if not isinstance(instruction, list):
        return None
    return next((mode for mode in ("fit", "fix") if mode in instruction), None)


def _parameter_diagnostics(snapshot, proximity):
    provenance = snapshot["provenance"]
    initial = provenance.get("model_configuration", {})
    effective = provenance.get("fitted_model_configuration", {})
    if not isinstance(initial, dict) or not isinstance(effective, dict):
        return []
    parameters = []
    for model, coefficients in snapshot["coefficients"].items():
        source = initial.get(model, {})
        returned = effective.get(model, {})
        source = source if isinstance(source, dict) else {}
        returned = returned if isinstance(returned, dict) else {}
        for name, value in coefficients.items():
            instruction = source.get(name)
            requested, actual = _mode(instruction), _mode(returned.get(name))
            bounds = instruction[1] if (
                isinstance(instruction, list) and len(instruction) >= 3
                and isinstance(instruction[1], list) and len(instruction[1]) == 2
            ) else None
            status = "not_checked"
            reason = (
                "Only explicit finite bounds on effectively fitted parameters "
                "are checked."
            )
            distances = None
            if actual == "fit" and bounds and all(_finite(v) for v in [*bounds, value]):
                low, high = bounds
                if high > low:
                    scale = max(abs(low), abs(high), abs(value), 1.0)
                    span = high / scale - low / scale
                    distances = [
                        (value / scale - low / scale) / span,
                        (high / scale - value / scale) / span,
                    ] if span > 0 else None
                    if value < low or value > high:
                        status = "outside"
                    elif value == low:
                        status = "at_lower"
                    elif value == high:
                        status = "at_upper"
                    elif distances and min(distances) <= proximity:
                        status = (
                            "near_lower" if distances[0] <= distances[1]
                            else "near_upper"
                        )
                    elif distances:
                        status = "interior"
                    reason = (
                        "Compared with caller-configured explicit bounds, "
                        "not inferred defaults."
                    )
            parameters.append({
                "model": model, "parameter": name, "value": value,
                "initial_value": instruction[0] if isinstance(instruction, list)
                and instruction else None,
                "requested_mode": requested, "effective_mode": actual,
                "explicit_bounds": bounds, "bound_status": status,
                "bound_reason": reason, "fractional_bound_distances": (
                    [_number_snapshot(distance) for distance in distances]
                    if distances is not None else None
                ),
            })
    return parameters


def build_fit_diagnostics(
    candidate: CandidateFit,
    *,
    temperature_breaks: Sequence[float] = DEFAULT_TEMPERATURE_BREAKS,
    bound_proximity_fraction: float = 0.01,
    prediction_breaks: Sequence[float] = (),
) -> dict[str, object]:
    """Describe supplied Cp objective rows; do not fit, reevaluate, or approve.

    Errors use predicted minus observed. Relative errors exclude observed zeros;
    their hard-constraint contributions are reported separately. Statistics are
    unweighted in-sample descriptions, not uncertainty or independent validation.
    Optional prediction-line breaks put an exact boundary row on the lower branch.
    """
    if not isinstance(candidate, CandidateFit):
        raise TypeError("candidate must be a CandidateFit.")
    _validate_options(temperature_breaks, bound_proximity_fraction)
    if (
        not isinstance(prediction_breaks, (list, tuple))
        or any(not _finite(value) for value in prediction_breaks)
        or any(a >= b for a, b in zip(prediction_breaks, prediction_breaks[1:]))
    ):
        raise ValueError("prediction_breaks must be a finite increasing list or tuple.")
    snapshot = candidate.to_dict()
    points, issue = _points(candidate, snapshot)
    experimental = [point for point in points if not point["synthetic"]]
    synthetic = [point for point in points if point["synthetic"]]
    scopes = {
        "experimental": _summary(experimental), "synthetic": _summary(synthetic),
        "all_objective_rows": _summary(points),
    }
    unbinned = {
        "experimental": _summary([
            p for p in experimental if not _finite(p["temperature"])
        ]),
        "synthetic": _summary([p for p in synthetic if not _finite(p["temperature"])]),
    }
    by_reference = [
        {"reference": label, **_summary([
            p for p in experimental if p["reference"] == label
        ])}
        for label in sorted({p["reference"] for p in experimental},
                            key=lambda x: (x is None, x))
    ]
    by_temperature = []
    edges = [None, *temperature_breaks, None]
    for lower, upper in zip(edges, edges[1:]):
        selected = [p for p in points if _finite(p["temperature"])
                    and (lower is None or p["temperature"] >= lower)
                    and (upper is None or p["temperature"] < upper)]
        by_temperature.append({
            "lower_inclusive": lower, "upper_exclusive": upper,
            "experimental": _summary([p for p in selected if not p["synthetic"]]),
            "synthetic": _summary([p for p in selected if p["synthetic"]]),
        })
    denominator = scopes["experimental"]["relative_sum_squares"]
    for summary in [*by_reference, *(row["experimental"] for row in by_temperature)]:
        value = summary["relative_sum_squares"]
        summary["experimental_objective_fraction"] = (
            value / denominator if _finite(value) and _finite(denominator)
            and denominator > 0 else None
        )
    parameters = _parameter_diagnostics(snapshot, bound_proximity_fraction)
    reported = snapshot["objective"]["value"]
    recomputed = scopes["all_objective_rows"]["relative_residual_norm"]
    evaluation = snapshot["provenance"].get("evaluation", {})
    comparison = {
        "reported": reported,
        "adapter_recomputed": evaluation.get("recomputed_objective")
        if isinstance(evaluation, dict) else None,
        "diagnostic_recomputed": recomputed,
        "reported_minus_diagnostic": _number_snapshot(reported - recomputed)
        if _finite(reported) and _finite(recomputed) else None,
    }
    warnings = []
    if issue:
        warnings.append(issue)
    if candidate.outcome != "converged":
        warnings.append(
            f"Candidate outcome is {candidate.outcome}; see optimizer diagnostics."
        )
    if scopes["experimental"]["status"] != "available":
        warnings.append(
            "Experimental error statistics are missing or partial; inspect counts."
        )
    if any(p["zero_constraint"] == "violated" for p in points):
        warnings.append(
            "Observed-zero constraints are violated; relative metrics exclude zeros."
        )
    if synthetic:
        warnings.append(
            "Synthetic targets are not measurements and are summarized separately."
        )
    if any(not _finite(p["temperature"]) for p in points):
        warnings.append(
            "Nonfinite temperatures are omitted from plots/bins; see unbinned counts."
        )
    if any(p["bound_status"] in (
        "outside", "at_lower", "at_upper", "near_lower", "near_upper"
    ) for p in parameters):
        warnings.append(
            "Some fitted parameters are near, at, or outside explicit bounds."
        )
    if any(p["requested_mode"] == "fit" and p["effective_mode"] == "fix"
           for p in parameters):
        warnings.append("Some requested fitted parameters became fixed in the backend.")
    warnings.append(
        "In-sample descriptive diagnostics only; no acceptance or export approval."
    )
    # Keep contributions numeric while assembling statistics. Only the returned
    # evidence is tagged; no input/report tags are decoded into scientific values.
    for point in points:
        value = point["objective_contribution"]
        if value is not None:
            point["objective_contribution"] = _number_snapshot(value)
    return {
        "schema_version": "1.0", "assessment_status": "unapproved",
        "outcome": candidate.outcome, "numerically_valid": candidate.numerically_valid,
        "numerical_issues": list(candidate.numerical_issues),
        "optimizer": snapshot["optimizer"], "objective": snapshot["objective"],
        "objective_comparison": comparison,
        "evaluation_issue": issue, "residual_sign": "predicted - observed",
        "normalization_basis": snapshot["provenance"].get("normalization_basis"),
        "relative_error_zero_policy": (
            "Exclude observed zeros; count hard constraints separately."
        ),
        "temperature_breaks": list(temperature_breaks),
        **({"prediction_breaks": list(prediction_breaks)} if prediction_breaks else {}),
        "bound_proximity_fraction": bound_proximity_fraction,
        "scopes": scopes, "by_reference": by_reference,
        "by_temperature": by_temperature, "unbinned": unbinned,
        "parameters": parameters,
        "points": points, "warnings": warnings,
    }
