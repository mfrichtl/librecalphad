"""Named binding for trusted two-state Gibbs-difference expressions."""

from collections.abc import Mapping
import math
from numbers import Real

import numpy as np
import symengine as se
import sympy as sp


def _twostate_expression(expression):
    if expression is None:
        raise ValueError("Two-state evaluation requires a Gibbs-difference expression.")
    expression = sp.sympify(expression)
    if any(str(symbol) == "P" for symbol in expression.free_symbols):
        raise ValueError("Two-state expressions do not support pressure dependence.")
    symbols = [symbol for symbol in expression.free_symbols if str(symbol) != "T"]
    if len({str(symbol) for symbol in symbols}) != len(symbols):
        raise ValueError("Two-state coefficient names must identify unique symbols.")
    return expression, symbols


def _bind_twostate_expression(
    expression, *, coefficients=None, parameters=None, allow_unbound=False,
):
    """Bind actual symbols, then canonicalize T for SymEngine differentiation.

    coefficients is a scalar mapping; parameters is the legacy named-sequence
    interface. Unrelated metadata is ignored, never used to choose coefficients.
    allow_unbound retains the energy helpers' symbolic-only compatibility path.
    """
    expression, symbols = _twostate_expression(expression)
    parameters = {} if parameters is None else parameters
    if coefficients is not None:
        if not isinstance(coefficients, Mapping):
            raise TypeError("Two-state coefficients must be a named mapping.")
        if any(str(symbol) in parameters for symbol in symbols):
            raise ValueError(
                "Supply coefficients or named parameter sequences, not both."
            )
    bindings = {}
    for symbol in symbols:
        name = str(symbol)
        if coefficients is not None:
            if name not in coefficients:
                raise ValueError(f"Missing two-state coefficient '{name}'.")
            value = coefficients[name]
        elif name in parameters:
            values = parameters[name]
            if (not isinstance(values, (list, tuple, np.ndarray))
                    or (isinstance(values, np.ndarray) and values.ndim != 1)
                    or len(values) == 0):
                raise ValueError(
                    f"Two-state parameter '{name}' must be a nonempty sequence, "
                    f"such as {name}=[value]."
                )
            value = values[0]
        elif allow_unbound:
            continue
        else:
            raise ValueError(
                f"Missing two-state parameter '{name}'; supply {name}=[value]."
            )
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"Two-state coefficient '{name}' must be scalar numeric.")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"Two-state coefficient '{name}' must be finite.")
        bindings[symbol] = value
    expression = expression.subs(bindings)
    expression = expression.xreplace({
        symbol: sp.Symbol("T") for symbol in expression.free_symbols
        if str(symbol) == "T"
    })
    return se.sympify(expression)


def _twostate_model_parameters(model):
    """Select expression-named fit/fix instructions, not caches or metadata."""
    _, symbols = _twostate_expression(model["expression"])
    parameters = {}
    for symbol in symbols:
        name = str(symbol)
        if name not in model:
            raise ValueError(f"two-state.{name} requires a named coefficient.")
        instruction = model[name]
        if not isinstance(instruction, (list, tuple)) or len(instruction) < 2:
            raise ValueError(f"two-state.{name} requires a value and 'fit' or 'fix'.")
        modes = [item for item in instruction
                 if isinstance(item, str) and item in ("fit", "fix")]
        if len(modes) != 1:
            raise ValueError(f"two-state.{name} requires exactly one 'fit' or 'fix'.")
        parameters[name] = instruction
    return parameters
