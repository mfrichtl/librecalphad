"""In-memory fit candidates; no fitting, file access, plugins, or promotion.

Callers supply named coefficients and predictions evaluated for the candidate.
Numerical validity here means finite supplied values, not physical validity,
agreement with measurements, complete model coverage, or assessment acceptance.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Literal, TypeAlias


FitOutcome: TypeAlias = Literal[
    "converged", "not_converged", "not_optimized", "invalid"
]
Number: TypeAlias = int | float


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def _require_number(value: Number, name: str) -> None:
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a Python int or float, not a boolean.")


def _finite(value: Number) -> bool:
    return type(value) is int or math.isfinite(value)


def _number_snapshot(value: Number) -> Number | dict[str, str]:
    if _finite(value):
        return value
    label = "NaN" if math.isnan(value) else (
        "Infinity" if value > 0 else "-Infinity"
    )
    return {"kind": "nonfinite", "value": label}


def _freeze_metadata(value, location="provenance", ancestors=()):
    """Detach finite JSON metadata and prevent nested mutation of the candidate."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Mapping) or isinstance(value, (list, tuple)):
        if id(value) in ancestors:
            raise ValueError(f"{location} must not contain cycles.")
        ancestors = (*ancestors, id(value))
        if isinstance(value, Mapping):
            result = {}
            for key, child in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"{location} keys must be strings.")
                result[key] = _freeze_metadata(child, f"{location}.{key}", ancestors)
            return MappingProxyType(result)
        return tuple(
            _freeze_metadata(child, f"{location}[{index}]", ancestors)
            for index, child in enumerate(value)
        )
    raise ValueError(
        f"{location} must contain finite JSON-compatible values; convert scientific "
        "objects and encode nonfinite bounds explicitly before construction."
    )


def _metadata_snapshot(value):
    if isinstance(value, Mapping):
        return {key: _metadata_snapshot(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_metadata_snapshot(child) for child in value]
    return value


@dataclass(frozen=True)
class FitObjective:
    """Describe the actual objective, including weighting and synthetic targets."""

    name: str
    definition: str
    units: str

    def __post_init__(self) -> None:
        for name in ("name", "definition", "units"):
            _require_text(getattr(self, name), name)

    def to_dict(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in ("name", "definition", "units")}


@dataclass(frozen=True)
class OptimizerDiagnostics:
    """Optimizer-reported facts, independent of candidate numerical validity.

    For an all-fixed evaluation use performed=False and success/status/method=None.
    Counts may be unknown (None); evaluations may include the all-fixed evaluation.
    model_evaluations counts measured combined-model calls during fitting, separate
    from backend-reported evaluations; it excludes subsequent prediction review.
    No optimizer status-code convention or objective threshold is inferred.
    """

    performed: bool
    success: bool | None
    status: int | None
    message: str
    method: str | None
    iterations: int | None = None
    evaluations: int | None = None
    model_evaluations: int | None = None

    def __post_init__(self) -> None:
        if type(self.performed) is not bool:
            raise TypeError("performed must be a boolean.")
        _require_text(self.message, "message")
        if self.performed:
            if type(self.success) is not bool:
                raise TypeError("An optimizer run requires boolean success.")
            _require_text(self.method, "method")
        elif any(value is not None for value in (
            self.success, self.status, self.method
        )):
            raise ValueError(
                "Without optimization, success, status, and method must be None."
            )
        if self.status is not None and type(self.status) is not int:
            raise TypeError("status must be a Python int or None.")
        for name in ("iterations", "evaluations", "model_evaluations"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative Python int or None.")
        if not self.performed and self.iterations not in (None, 0):
            raise ValueError(
                "An all-fixed evaluation cannot have optimizer iterations."
            )

    def to_dict(self) -> dict[str, str | int | bool | None]:
        snapshot = {
            name: getattr(self, name) for name in (
                "performed", "success", "status", "message", "method",
                "iterations", "evaluations",
            )
        }
        # Preserve exact round-trips of completed bundles predating this count.
        if self.model_evaluations is not None:
            snapshot["model_evaluations"] = self.model_evaluations
        return snapshot


@dataclass(frozen=True)
class CandidateFit:
    """An unapproved numerical result with caller-declared data/model provenance.

    coefficients maps model names to named fitted AND fixed numeric coefficients;
    it is not the legacy fitter's lists of instructions, bounds, and vector indices.
    predictions is a flattened sequence evaluated at caller-declared conditions.
    The contract checks supplied numbers only; it does not evaluate models or
    establish that coefficients, predictions, and objective describe the same run.
    Empty predictions are invalid, never evidence of a valid evaluation.

    Keep model definitions, bounds, evaluation conditions, selected data, and
    normalization declarations in provenance. No Fe-specific conventions, export
    support, scientific acceptance, or automatic downstream eligibility are inferred.
    """

    coefficients: Mapping[str, Mapping[str, Number]]
    objective: FitObjective
    objective_value: Number
    optimizer: OptimizerDiagnostics
    predictions: tuple[Number, ...] | list[Number]
    provenance: Mapping[str, object]
    outcome: FitOutcome = field(init=False)
    numerical_issues: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.objective, FitObjective):
            raise TypeError("objective must be a FitObjective.")
        if not isinstance(self.optimizer, OptimizerDiagnostics):
            raise TypeError("optimizer must be OptimizerDiagnostics.")
        if not isinstance(self.coefficients, Mapping) or not self.coefficients:
            raise ValueError("coefficients must be a nonempty model-name mapping.")
        issues = []
        coefficients = {}
        for model, values in self.coefficients.items():
            _require_text(model, "model name")
            if not isinstance(values, Mapping):
                raise TypeError(f"coefficients.{model} must be a named mapping.")
            coefficients[model] = {}
            for name, value in values.items():
                _require_text(name, "coefficient name")
                location = f"coefficients.{model}.{name}"
                _require_number(value, location)
                coefficients[model][name] = value
                if not _finite(value):
                    issues.append(f"{location} is nonfinite.")
            coefficients[model] = MappingProxyType(coefficients[model])
        _require_number(self.objective_value, "objective_value")
        if not _finite(self.objective_value):
            issues.append("objective_value is nonfinite.")
        if not isinstance(self.predictions, (list, tuple)):
            raise TypeError("predictions must be a flattened list or tuple of numbers.")
        predictions = tuple(self.predictions)
        if not predictions:
            issues.append("No predictions were supplied.")
        for index, value in enumerate(predictions):
            _require_number(value, f"predictions[{index}]")
            if not _finite(value):
                issues.append(f"predictions[{index}] is nonfinite.")
        if not isinstance(self.provenance, Mapping):
            raise TypeError("provenance must be a mapping with string keys.")
        object.__setattr__(self, "coefficients", MappingProxyType(coefficients))
        object.__setattr__(self, "predictions", predictions)
        object.__setattr__(self, "provenance", _freeze_metadata(self.provenance))
        object.__setattr__(self, "numerical_issues", tuple(issues))
        if issues:
            outcome = "invalid"
        elif not self.optimizer.performed:
            outcome = "not_optimized"
        else:
            outcome = "converged" if self.optimizer.success else "not_converged"
        object.__setattr__(self, "outcome", outcome)

    @property
    def numerically_valid(self) -> bool:
        """Check finite coefficients/objective and nonempty finite predictions only."""
        return not self.numerical_issues

    def to_dict(self) -> dict[str, object]:
        """Return a detached strict-JSON snapshot; nonfinite numbers remain explicit."""
        return {
            "schema_version": "1.0",
            "coefficients": {
                model: {name: _number_snapshot(value) for name, value in values.items()}
                for model, values in self.coefficients.items()
            },
            "objective": {
                **self.objective.to_dict(),
                "value": _number_snapshot(self.objective_value),
            },
            "optimizer": self.optimizer.to_dict(),
            "predictions": [_number_snapshot(value) for value in self.predictions],
            "provenance": _metadata_snapshot(self.provenance),
            "outcome": self.outcome,
            "numerically_valid": self.numerically_valid,
            "numerical_issues": list(self.numerical_issues),
        }
