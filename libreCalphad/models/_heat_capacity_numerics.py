"""Numerical coordinates and aligned residuals, without model or dataset discovery."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass
class _RelativeResiduals:
    values: np.ndarray
    nonzero_observations: np.ndarray
    zero_constraint_violations: np.ndarray
    nonfinite_inputs: np.ndarray

    def norm(self):
        if np.any(self.zero_constraint_violations) or np.any(self.nonfinite_inputs):
            return np.inf
        # Exclude matching zeros to retain the legacy summation order exactly.
        return np.sqrt(np.sum(np.square(self.values[self.nonzero_observations])))


def _relative_residuals(predicted, observed):
    """Keep aligned rows; invalid rows have NaN placeholders and explicit masks.

    NaN placeholders are not solver penalties. A finite-residual backend must
    separately handle/reject unavailable or violated constraints, never drop them.
    """
    predicted, observed = np.asarray(predicted), np.asarray(observed)
    if predicted.shape != observed.shape:
        raise ValueError("Predicted and observed Cp must have identical shapes.")
    finite = np.isfinite(predicted) & np.isfinite(observed)
    nonzero = observed != 0
    violations = finite & ~nonzero & (predicted != 0)
    dtype = np.result_type(predicted.dtype, observed.dtype)
    if dtype.kind not in "fc":
        dtype = np.dtype(float)
    values = np.full(observed.shape, np.nan, dtype=dtype)
    values[finite & ~nonzero & ~violations] = 0.0
    usable = finite & nonzero
    values[usable] = (predicted[usable] - observed[usable]) / observed[usable]
    return _RelativeResiduals(values, nonzero, violations, ~finite)


@dataclass
class _ParameterScaling:
    scales: np.ndarray
    initial: np.ndarray
    bounds: tuple
    names: list
    evidence: dict

    def to_physical(self, values):
        # Preserve nonfinite failed-fit results for candidate diagnostics.
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(values) * self.scales


def _scaled_coordinates(values, scales, location):
    values = np.asarray(values, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = values / scales
    finite = np.isfinite(values)
    if np.any(finite & (~np.isfinite(scaled) | ((values != 0) & (scaled == 0)))):
        raise ValueError(
            f"{location} cannot be represented with these parameter_scales."
        )
    return scaled


def _prepare_parameter_scaling(params, bounds, models, parameter_scales):
    """Resolve explicit named scales only against effective prepared fit variables."""
    if parameter_scales is None:
        return None
    if not isinstance(parameter_scales, Mapping):
        raise TypeError("parameter_scales must be a model/coefficient mapping or None.")
    names = [None] * len(params)
    for model, instructions in models.items():
        for name, values in instructions.items():
            if (isinstance(values, (list, tuple)) and len(values) >= 3
                    and isinstance(values[-2], str) and values[-2] == "fit"
                    and type(values[-1]) is int):
                index = values[-1]
                if not 0 <= index < len(params) or names[index] is not None:
                    raise ValueError(
                        "Prepared fitted coefficient indices are inconsistent."
                    )
                names[index] = (model, name)
    if any(name is None for name in names):
        raise ValueError("Prepared fit variables lack unique named coefficients.")
    supplied = {}
    for model, coefficients in parameter_scales.items():
        if not isinstance(model, str) or not isinstance(coefficients, Mapping):
            raise TypeError(
                "parameter_scales requires model names and coefficient mappings."
            )
        if not coefficients:
            raise ValueError(f"parameter_scales.{model} must not be empty.")
        for name, scale in coefficients.items():
            if not isinstance(name, str):
                raise TypeError("parameter_scales coefficient names must be strings.")
            message = f"parameter_scales.{model}.{name} must be finite and positive."
            if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, Real):
                raise ValueError(message)
            try:
                scale = float(scale)
            except (OverflowError, ValueError) as error:
                raise ValueError(message) from error
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(message)
            supplied[model, name] = scale
    expected = set(names)
    if set(supplied) != expected:
        missing = sorted(f"{m}.{n}" for m, n in expected - supplied.keys())
        unexpected = sorted(f"{m}.{n}" for m, n in supplied.keys() - expected)
        raise ValueError(
            "parameter_scales must cover exactly the effective fitted coefficients; "
            f"missing={missing}, unexpected={unexpected}."
        )
    scales = np.array([supplied[name] for name in names])
    physical_initial = np.asarray(params, dtype=float)
    if not np.all(np.isfinite(physical_initial)):
        raise ValueError("Scaled initial coefficients must be finite.")
    physical_bounds = np.asarray(bounds, dtype=float).reshape(-1, 2)
    if (np.any(np.isnan(physical_bounds)) or np.any(
            physical_bounds[:, 0] > physical_bounds[:, 1])
            or np.any(np.isposinf(physical_bounds[:, 0]))
            or np.any(np.isneginf(physical_bounds[:, 1]))):
        raise ValueError("Scaled parameter bounds must be ordered and not NaN.")
    initial = _scaled_coordinates(physical_initial, scales, "Initial coefficients")
    scaled_bounds = _scaled_coordinates(physical_bounds, scales[:, None], "Bounds")
    if np.any((physical_bounds[:, 0] < physical_bounds[:, 1])
              & (scaled_bounds[:, 0] >= scaled_bounds[:, 1])):
        raise ValueError("parameter_scales collapse a nonzero bound interval.")
    evidence = {"convention": "physical = scale * optimizer", "parameters": {}}
    for index, (model, name) in enumerate(names):
        evidence["parameters"].setdefault(model, {})[name] = {
            "scale": float(scales[index]),
            "physical_initial": float(physical_initial[index]),
            "physical_bounds": physical_bounds[index].tolist(),
            "optimizer_initial": float(initial[index]),
            "optimizer_bounds": scaled_bounds[index].tolist(),
        }
    return _ParameterScaling(
        scales, initial, tuple(map(tuple, scaled_bounds)), names, evidence,
    )
