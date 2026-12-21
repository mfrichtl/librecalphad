"""
Segmented regression approach to modeling the heat capacity of a solid described by Roslyakova et
al. [1]. Uses ESPEI to load experimental datasets of CPM measurements for fitting. At low
temperatures, either the Debye or Einstein models can be used. The Holzapfel model [2] is used to
create an analytical expression for the Debye model. If a magnetic transition takes place,
the magnetic model developed by Xiong et al. [2] is used. Parameters for this model can be provided
by a pycalphad Database object or directly provided.

Notes: Assuming alpha == tau in [1]

    References:
    [1] - I. Roslyakova, B. Sundman, H. Dette, L. Zhang, and I. Steinbach, “Modeling of Gibbs
    energies of pure elements down to 0 K using segmented regression,” Calphad, vol. 55,
    pp. 165–180, Dec. 2016, doi: 10.1016/j.calphad.2016.09.001.

    [2] - E. Brosh, “Application of Holzapfel’s Analytic Expression for Approximating the Debye
    Heat Capacity Function in CALPHAD Databases,” Journal of Phase Equilibria and Diffusion, vol. 46,
    no. 4, pp. 357–365, Jul. 2025, doi: 10.1007/s11669-025-01201-7.

    [3] - W. Xiong, Q. Chen, P. A. Korzhavyi, and M. Selleby, “An improved magnetic model for
    thermodynamic modeling,” Calphad, vol. 39, pp. 11–20, 2012.
"""

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from libreCalphad.models.debye_quadrature import debye_quadrature_modes, quadrature_block
from libreCalphad.models._twostate import (
    _bind_twostate_expression,
    _twostate_model_parameters,
)
from libreCalphad.models._heat_capacity_numerics import (
    _prepare_parameter_scaling,
    _relative_residuals,
)
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from pycalphad import calculate, variables as v
from scipy.integrate import quad
from scipy.optimize import curve_fit, least_squares, minimize
import symengine as se
import sympy as sp
from tinydb import where
import warnings
import yaml

R = float(v.R)  # J/(mol K)
N = 6.02214076e23
P, T = se.symbols("P T")
_XIONG_CONVENTION = "xiong-2012-eq13"
_MELT_INPUTS = ("T_melt", "T_high", "liquid_Cp")
_MELT_COEFFICIENTS = ("A", "B", "C")
_MELT_PERSISTENT = ("einstein", "debye_quadrature", "xiong", "two-state")
# Holzapfel parameters
w0 = 5.657e-2
w1 = 3.911e-2
f1 = 4.155e-1
f2 = 8.116e-1
w2 = 9.0432e-1
aD = 5.133e-2


def _symbolic_coefficient_symbols(expression):
    """Select actual coefficient symbols, without assuming a free-symbol order."""
    if any(str(symbol) == "P" for symbol in expression.free_symbols):
        raise ValueError("Symbolic Cp does not support pressure-dependent expressions.")
    symbols = [symbol for symbol in expression.free_symbols if str(symbol) != "T"]
    if len({str(symbol) for symbol in symbols}) != len(symbols):
        raise ValueError("Symbolic Cp coefficient names must identify unique symbols.")
    return symbols


def _symbolic_model_parameters(model, model_name="symbolic"):
    """Read only expression-named instructions; caches/metadata are not parameters."""
    expression = model["expression"]
    if isinstance(expression, str):
        expression = sp.parse_expr(expression)
    elif not isinstance(expression, (sp.Basic, se.Basic)):
        expression = sp.sympify(expression)
    parameters = {}
    for symbol in _symbolic_coefficient_symbols(expression):
        name = str(symbol)
        if name not in model:
            raise ValueError(f"{model_name}.{name} requires a named coefficient.")
        instruction = model[name]
        if not isinstance(instruction, (list, tuple)) or len(instruction) < 2:
            raise ValueError(
                f"{model_name}.{name} requires a value and 'fit' or 'fix'."
            )
        if isinstance(instruction[0], (bool, np.bool_)) or not isinstance(
            instruction[0], Real
        ):
            raise TypeError(
                f"{model_name}.{name} must be a scalar numeric coefficient."
            )
        modes = [
            item
            for item in instruction
            if isinstance(item, str) and item in ("fit", "fix")
        ]
        if len(modes) != 1:
            raise ValueError(
                f"{model_name}.{name} requires exactly one 'fit' or 'fix'."
            )
        parameters[name] = instruction
    return parameters


def _symbolic_Cp(
    T_arr=0,
    variable_values=None,
    expression="",
    temp_bounds=(),
    *,
    coefficients=None,
):
    """Evaluate Cp with named coefficients, or the legacy positional vector.

    Model-based callers must supply coefficients. Positional vectors retain the
    legacy free-symbol order (excluding T); that order is not a named contract.
    """
    if isinstance(expression, str):
        expression = sp.parse_expr(expression)
        expression = se.sympify(expression)
    elif not isinstance(expression, (sp.Basic, se.Basic)):
        expression = sp.sympify(expression)
    coefficient_symbols = _symbolic_coefficient_symbols(expression)
    if coefficients is not None:
        if variable_values is not None:
            raise ValueError("Supply coefficients or variable_values, not both.")
        missing = [
            str(symbol)
            for symbol in coefficient_symbols
            if str(symbol) not in coefficients
        ]
        if missing:
            raise ValueError(f"Missing symbolic Cp coefficients: {sorted(missing)}.")
        substitutions = {
            symbol: coefficients[str(symbol)] for symbol in coefficient_symbols
        }
    else:
        values = [] if variable_values is None else variable_values
        if len(values) != len(coefficient_symbols):
            raise ValueError(
                "variable_values must match the symbolic coefficient count."
            )
        substitutions = dict(zip(coefficient_symbols, values))
    temperature_symbols = [
        symbol for symbol in expression.free_symbols if str(symbol) == "T"
    ]

    if len(temp_bounds) == 0:
        temp_bounds = (0, 10000)

    def evaluate(temp):
        if not (temp > temp_bounds[0] and temp <= temp_bounds[1]):
            return 0.0
        # Bind actual symbol objects so SymPy assumptions do not break lookup.
        bindings = {**substitutions, **{symbol: temp for symbol in temperature_symbols}}
        return np.float64(expression.subs(bindings))

    if np.isscalar(T_arr):
        return evaluate(T_arr)
    return np.array([evaluate(temp) for temp in T_arr])


def _twostate_Cp(
    T_arr=0,
    expression=None,
    symbols=None,
    *,
    coefficients=None,
    **kwargs,
):
    """Return two-state Cp from a Gibbs difference supplied as expression.

    The excited-state fraction is exp(-delta_G/(R*T))/(1+exp(-delta_G/(R*T))).
    This follows from G=-R*T*log(1+exp(-delta_G/(R*T))) for equal degeneracies.
    Bind coefficients by expression name using scalar coefficients or legacy
    keyword sequences. symbols is compatibility metadata, not binding authority.
    Nonfinite evaluated Cp retains the legacy nan_to_num behavior.
    """
    # Following the approach from Becker2013

    expression = _bind_twostate_expression(
        expression,
        coefficients=coefficients,
        parameters=kwargs,
    )

    twostate_Cp = _twostate_capacity_expression(expression)
    temperatures = np.asarray(T_arr, dtype=float)
    ret_arr = np.array(
        [np.float64(twostate_Cp.subs(T, float(temp))) for temp in temperatures.flat]
    ).reshape(temperatures.shape)
    ret_arr = np.nan_to_num(ret_arr)
    return ret_arr.item() if temperatures.ndim == 0 else ret_arr


def _twostate_capacity_expression(gap):
    dH = -(T**2) * (gap / T).diff(T)
    population_ratio = se.exp(-gap / (R * T))
    return (
        population_ratio / (1 + population_ratio) * dH.diff(T)
        + R * (dH / (R * T)) ** 2 * population_ratio / (1 + population_ratio) ** 2
    )


def _holzapfel_debye_Cp(T_arr=0, thetaD=0):
    def _calc_holzapfel_Cp(x):
        if x == 0:
            return 0
        term1 = 4 / aD * x**3 / (1 + x**3 / (aD * w0))
        term2 = -3 / (aD**2 * w0) * x**6 / (1 + x**3 / (aD * w0)) ** 2
        term3 = w1 * (f1 / x) ** 2 * np.exp(-f1 / x) / (1 - np.exp(-f1 / x)) ** 2
        term4 = w2 * (f2 / x) ** 2 * np.exp(-f2 / x) / (1 - np.exp(-f2 / x)) ** 2
        return 3 * R * np.sum([term1, term2, term3, term4])

    if isinstance(T_arr, (int, float)):
        x = T_arr / thetaD
        ret_arr = _calc_holzapfel_Cp(x)

    else:
        ret_arr = np.array([])
        for temp in T_arr:
            x = temp / thetaD
            Cp = _calc_holzapfel_Cp(x)
            ret_arr = np.append(ret_arr, Cp)
    ret_arr = np.nan_to_num(ret_arr)
    return ret_arr


def _melt_Cp(temperatures, T_melt, A, B, C):
    """Evaluate the replacement on its upper branch, including its join limit."""
    ratio = (T_melt / temperatures) ** 6
    return A + ratio * (B + ratio * C)


def _linear_Cp(T_arr=0, alpha=0, T_melt=0):
    if isinstance(T_arr, (int, float)):
        if T_arr <= T_melt:
            ret_arr = alpha * T_arr
        else:
            ret_arr = 0
    else:
        ret_arr = np.array([])
        for temp in T_arr:
            if temp <= T_melt:
                Cp = alpha * temp
            else:
                Cp = 0
            ret_arr = np.append(ret_arr, Cp)
    return ret_arr


def _bent_cable_Cp(T_arr=0, beta_1=0, beta_2=0, tau=0, gamma=0, T_melt=0):
    def _q(temp, tau, gamma):
        def _indfunc1(temp, tau, gamma):
            if np.abs(temp - tau) <= gamma:
                return 1
            else:
                return 0

        def _indfunc2(temp, tau, gamma):
            if temp > tau + gamma:
                return 1
            else:
                return 0

        return ((temp - tau + gamma) ** 2 / (4 * gamma)) * _indfunc1(
            temp, tau, gamma
        ) + (temp - tau) * _indfunc2(temp, tau, gamma)

    if isinstance(T_arr, (int, float)):
        if T_arr == 0 or T_arr > T_melt:
            return 0
        return beta_1 * T_arr + beta_2 * _q(T_arr, tau, gamma)
    else:
        ret_arr = np.array([])
        for temp in T_arr:
            if temp == 0 or temp > T_melt:
                Cp = 0
            else:
                Cp = beta_1 * temp + beta_2 * _q(temp, tau, gamma)
            ret_arr = np.append(ret_arr, Cp)
        return ret_arr


def _einstein_Cp(T_arr=0, theta=0):
    """Calculate Einstein heat capacity for a scalar or sequence of temperatures."""

    def _calc_einstein_Cp(temp):
        if temp == 0:
            return 0
        return (
            3
            * R
            * (theta / temp) ** 2
            * np.exp(theta / temp)
            / (np.exp(theta / temp) - 1) ** 2
        )

    if np.isscalar(T_arr):
        ret_arr = _calc_einstein_Cp(T_arr)
    else:
        ret_arr = np.array([])
        for temp in T_arr:
            ret_arr = np.append(ret_arr, _calc_einstein_Cp(temp))
    ret_arr = np.nan_to_num(ret_arr)  # replace nan with 0
    return ret_arr


def _debye_Cp(T_arr=0, theta=0):
    """Calculate numerical Debye heat capacity for scalar or sequence temperatures."""

    def _integrand(x):
        if x == 0:
            return 0
        # Equivalent to exp(x)/(exp(x)-1)**2 without positive-exponential overflow.
        return x**4 * np.exp(-x) / np.expm1(-x) ** 2

    def _calc_debye_Cp(temp):
        if temp == 0:
            return 0
        integral = quad(_integrand, 0, theta / temp)[0]
        return 9 * R * (temp / theta) ** 3 * integral

    if np.isscalar(T_arr):
        ret_arr = _calc_debye_Cp(T_arr)
    else:
        ret_arr = np.array([])
        for temp in T_arr:
            ret_arr = np.append(ret_arr, _calc_debye_Cp(temp))
    return ret_arr


def _xiong_Cp(T_arr=0, beta=0, p=0, Tc=0, Tn=0):
    """Return branchwise magnetic Cp from the corrected Xiong Gibbs equation."""

    def _D(p):
        return 0.33471979 + 0.49649686 * (1 / p - 1)

    def _g(tau, p):
        # Heat-capacity series from -T*d²G/dT², not the Gibbs-energy g(tau).
        if tau <= 0:
            return 0
        elif tau <= 1:
            return (
                0.63570895
                * (1 / p - 1)
                * (2 * tau**3 + 2 / 3 * tau**9 + 2 / 5 * tau**15 + 2 / 7 * tau**21)
            ) / _D(p)
        else:
            return (
                1
                / _D(p)
                * (2 * tau**-7 + 2 / 3 * tau**-21 + 2 / 5 * tau**-35 + 2 / 7 * tau**-49)
            )

    if Tc == 0 and Tn != 0:
        T_crit = Tn
    else:
        T_crit = Tc
    amplitude = R * np.log1p(np.maximum(beta, 0))
    if isinstance(T_arr, (int, float)):
        if T_arr == 0:
            return 0
        tau = T_arr / T_crit
        return amplitude * _g(tau, p)
    else:
        ret_arr = np.array([])
        for temp in T_arr:
            if temp == 0:
                Cp = 0
            else:
                tau = temp / T_crit
                Cp = amplitude * _g(tau, p)
            ret_arr = np.append(ret_arr, Cp)
        return ret_arr


def _calc_RSE(model_array, Cp_array, x):
    """Return the relative-residual norm, treating observed zeros as constraints."""
    model_array, Cp_array = np.asarray(model_array), np.asarray(Cp_array)
    # Retain the legacy early exit before any arithmetic on invalid objectives.
    if (
        not np.all(np.isfinite(model_array))
        or not np.all(np.isfinite(Cp_array))
        or np.any((Cp_array == 0) & (model_array != 0))
    ):
        return np.inf
    return _relative_residuals(model_array, Cp_array).norm()


def _heat_capacity_residuals(x, arg_dict):
    """Evaluate residuals/masks on the exact prepared objective rows, in order."""
    return _relative_residuals(
        _evaluate_heat_capacity(x, arg_dict),
        arg_dict["Cp_array"],
    )


def _fit_heat_capacity(x, arg_dict):
    """Evaluate the unchanged relative-residual objective used by the optimizer."""
    return _calc_RSE(_evaluate_heat_capacity(x, arg_dict), arg_dict["Cp_array"], x)


def _debye_quadrature_Cp(T_arr, theta, order):
    """Thermal lattice Cp; negative exponents avoid cryogenic overflow."""
    modes = debye_quadrature_modes(theta, order)
    temperatures = np.asarray(T_arr, dtype=float)
    if np.any(~np.isfinite(temperatures)) or np.any(temperatures < 0):
        raise ValueError("Quadrature temperatures must be finite and nonnegative.")
    with np.errstate(divide="ignore", over="ignore"):
        u = np.asarray(modes["theta"]) / temperatures[..., None]
    # The kernel rounds to zero for u>800 and to one at vanishing u.
    safe = np.minimum(u, 800.)
    ratio = np.divide(safe, -np.expm1(-safe), out=np.ones_like(safe), where=safe != 0)
    return 3*R * ((ratio**2 * np.exp(-safe)) @ modes["weights"])


def _evaluate_heat_capacity(x, arg_dict):
    """
    Evaluate the combined Cp array using the optimizer's model and masking rules.
    """

    temperature_array = arg_dict["temperature_array"]
    Cp_array = arg_dict["Cp_array"]
    models = arg_dict["models"]

    model_Cp = np.zeros(len(Cp_array))
    if "debye_quadrature" in models:
        theta, order = quadrature_block(models)
        instruction = models["debye_quadrature"]["theta"]
        if isinstance(instruction, (list, tuple)) and "fit" in instruction:
            theta = x[instruction[-1]]
        model_Cp += _debye_quadrature_Cp(temperature_array, theta, order)
    elif "einstein" in list(models.keys()):
        model_params = []
        einstein_dict = models["einstein"]
        theta_list = einstein_dict["theta"]
        if "fit" in theta_list:
            idx = theta_list[-1]
            model_Cp += _einstein_Cp(T_arr=temperature_array, theta=x[idx])
        else:
            model_Cp += _einstein_Cp(T_arr=temperature_array, theta=theta_list[0])
    elif "holzapfel" in list(models.keys()):
        model_params = []
        holzapfel_dict = models["holzapfel"]
        theta_list = holzapfel_dict["theta"]
        if "fit" in theta_list:
            idx = theta_list[-1]
            model_Cp += _holzapfel_debye_Cp(T_arr=temperature_array, thetaD=x[idx])
        else:
            model_Cp += _holzapfel_debye_Cp(
                T_arr=temperature_array, thetaD=theta_list[0]
            )
    elif "debye" in models:
        theta_list = models["debye"]["theta"]
        theta = x[theta_list[-1]] if "fit" in theta_list else theta_list[0]
        model_Cp += _debye_Cp(T_arr=temperature_array, theta=theta)
    for symbolic_key in [key for key in list(models.keys()) if "symbolic" in key]:
        symbolic_dict = models[symbolic_key]
        model_params = {
            name: x[instruction[-1]] if "fit" in instruction else instruction[0]
            for name, instruction in _symbolic_model_parameters(
                symbolic_dict, symbolic_key
            ).items()
        }
        model_Cp = model_Cp + _symbolic_Cp(
            T_arr=temperature_array,
            coefficients=model_params,
            expression=symbolic_dict["expression"],
            temp_bounds=symbolic_dict.get("temp_bounds", (0, np.inf)),
        )
    if "xiong" in list(models.keys()):
        model_params = []
        # Need beta, p, and Tc (or Tn)
        xiong_dict = models["xiong"]
        beta_list = xiong_dict["beta"]
        if "fit" in beta_list:
            idx = beta_list[-1]
            beta = x[idx]
        else:
            beta = beta_list[0]

        structure_factor_list = xiong_dict["p"]
        if "fit" in structure_factor_list:
            idx = structure_factor_list[-1]
            structure_factor = x[idx]
        else:
            structure_factor = structure_factor_list[0]

        if "Tc" in list(xiong_dict.keys()):
            temp = "Tc"
        else:
            temp = "Tn"
        critical_temp_list = xiong_dict[temp]
        if "fit" in critical_temp_list:
            idx = critical_temp_list[-1]
            critical_temp = x[idx]
        else:
            critical_temp = critical_temp_list[0]
        magnetic_Cp = _xiong_Cp(
            T_arr=temperature_array, beta=beta, p=structure_factor, Tc=critical_temp
        )
        model_Cp += magnetic_Cp
    if "bcm" in list(models.keys()):
        bcm_dict = models["bcm"]
        model_params = {}
        for param in ["beta_1", "beta_2", "tau", "gamma", "T_melt"]:
            param_list = bcm_dict[param]
            if "fit" in param_list:
                idx = param_list[-1]
                model_params[param] = x[idx]
            else:
                model_params[param] = param_list[0]
        model_Cp += _bent_cable_Cp(T_arr=temperature_array, **model_params)
    if "two-state" in list(models.keys()):
        twostate_dict = models["two-state"]
        coefficients = {
            name: x[instruction[-1]] if "fit" in instruction else instruction[0]
            for name, instruction in _twostate_model_parameters(twostate_dict).items()
        }
        model_Cp += _twostate_Cp(
            T_arr=temperature_array,
            expression=twostate_dict["expression"],
            coefficients=coefficients,
        )
    if "linear" in list(models.keys()):
        linear_dict = models["linear"]
        model_params = {}
        for param in ["alpha", "T_melt"]:
            param_list = linear_dict[param]
            if "fit" in param_list:
                idx = param_list[-1]
                model_params[param] = x[idx]
            else:
                model_params[param] = param_list[0]
        model_Cp += _linear_Cp(T_arr=temperature_array, **model_params)

    return model_Cp


def _melt_fixed_value(block, name):
    instruction = block.get(name)
    if (not isinstance(instruction, (tuple, list)) or len(instruction) != 2
            or instruction[1] != "fix" or isinstance(instruction[0], (bool, np.bool_))
            or not isinstance(instruction[0], Real) or not np.isfinite(instruction[0])):
        raise ValueError(f"melt.{name} requires [finite value, 'fix'].")
    return float(instruction[0])


def _melt_expression(expression, model_name):
    expression = sp.sympify(expression)
    if (not isinstance(expression, sp.Expr) or expression.has(sp.Piecewise)
            or any(node.func not in (sp.exp, sp.log)
                   for node in expression.atoms(sp.Function))):
        raise ValueError(f"{model_name} with melt requires a smooth analytic expression.")
    return expression


def _melt_inputs(models, *, fitting=False):
    block = models["melt"]
    allowed = set(_MELT_INPUTS if fitting else (*_MELT_INPUTS, *_MELT_COEFFICIENTS))
    if not isinstance(block, Mapping) or set(block) - allowed:
        raise ValueError(
            "melt requires fixed T_melt, T_high, and liquid_Cp; A/B/C are derived. "
            "Legacy a/b/c and melt reference offsets are unsupported."
        )
    T_melt, T_high, liquid_Cp = (_melt_fixed_value(block, name) for name in _MELT_INPUTS)
    if not 0 < T_melt < T_high:
        raise ValueError("melt requires 0 < T_melt < T_high.")
    for name, model in models.items():
        if name.startswith("symbolic"):
            bounds = model.get("temp_bounds", (0, np.inf))
            if (not isinstance(bounds, (list, tuple, np.ndarray))
                    or np.ndim(bounds) != 1 or len(bounds) != 2
                    or any(not isinstance(bound, Real) or isinstance(bound, (bool, np.bool_))
                           for bound in bounds)
                    or not bounds[0] < bounds[1]):
                raise ValueError(f"{name} with melt requires ordered temperature bounds.")
            _melt_expression(model["expression"], name)
        elif name == "two-state":
            _melt_expression(model["expression"], name)
        elif name not in ("melt", "offset", "einstein", "debye_quadrature", "xiong"):
            raise ValueError(f"{name} is unsupported with the Chen–Sundman melt model.")
    return T_melt, T_high, liquid_Cp


def _finite_melt_expression_value(expression, symbol, temperature, label):
    try:
        value = float(expression.subs({symbol: temperature}))
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"{label} is undefined at {temperature:g} K.") from exc
    if not np.isfinite(value):
        raise ValueError(f"{label} is nonfinite at {temperature:g} K.")
    return value


def _derive_melt_continuation(models, *, native_gd_Cp_at_T_high=0.):
    """Solve and verify Chen–Sundman using the named values in a solid recipe."""
    T_melt, T_high, liquid_Cp = _melt_inputs(models)
    replaced_Cp = 0.
    replaced_slope = 0.
    temperature = sp.Symbol("T", positive=True)
    for name, model in models.items():
        if not name.startswith("symbolic"):
            continue
        lower, upper = model.get("temp_bounds", (0, np.inf))
        if lower < T_melt <= upper:
            expression = _melt_expression(model["expression"], name)
            symbols = _symbolic_coefficient_symbols(expression)
            if missing := sorted(str(symbol) for symbol in symbols if str(symbol) not in model):
                raise ValueError(f"{name} requires named coefficients: {missing}.")
            substitutions = {
                symbol: model[str(symbol)][0] for symbol in symbols
            }
            substitutions.update({
                symbol: temperature for symbol in expression.free_symbols
                if str(symbol) == "T"
            })
            bound = _melt_expression(expression.xreplace(substitutions), name)
            replaced_Cp += _finite_melt_expression_value(bound, temperature, T_melt, name)
            replaced_slope += _finite_melt_expression_value(
                bound.diff(temperature), temperature, T_melt, f"{name} Cp slope",
            )

    # Smooth persistent terms cancel from both matching equations at T_melt.
    # At T_high subtract their actual finite-temperature Cp, not a lattice limit.
    persistent_Cp_high = 0.
    if "debye_quadrature" in models:
        persistent_Cp_high += _debye_quadrature_Cp(T_high, *quadrature_block(models))
    if "einstein" in models:
        theta = models["einstein"]["theta"][0]
        if not np.isfinite(theta) or theta <= 0:
            raise ValueError("Einstein theta with melt must be finite and positive.")
        persistent_Cp_high += _einstein_Cp(T_high, theta)
    if "xiong" in models:
        xiong = models["xiong"]
        critical = xiong["Tc" if "Tc" in xiong else "Tn"][0]
        beta, p = xiong["beta"][0], xiong["p"][0]
        if beta > 0 and critical == T_melt:
            raise ValueError("The active Xiong transition cannot coincide with T_melt.")
        if not np.all(np.isfinite([beta, p, critical])) or not 0 < p <= 1:
            raise ValueError("Xiong with melt requires finite values and 0 < p <= 1.")
        persistent_Cp_high += _xiong_Cp(T_high, beta=beta, p=p, Tc=critical)
    two_state_Cp_high = native_gd_Cp_at_T_high
    if "two-state" in models:
        two_state = models["two-state"]
        gap = _bind_twostate_expression(two_state["expression"], parameters=two_state)
        capacity = _twostate_capacity_expression(gap)
        _finite_melt_expression_value(capacity, T, T_melt, "Two-state Cp")
        _finite_melt_expression_value(capacity.diff(T), T, T_melt, "Two-state Cp slope")
        two_state_Cp_high = _finite_melt_expression_value(
            capacity, T, T_high, "Two-state Cp",
        )
    persistent_Cp_high += two_state_Cp_high
    replacement_high = liquid_Cp - persistent_Cp_high
    # Solve in the shifted variable x-1, where x=(T_melt/T)^6. The value
    # and slope at x=1 fix the constant and linear terms of this quadratic.
    delta = (T_melt / T_high) ** 6 - 1
    if delta == 0:
        raise ValueError("melt.T_high is numerically indistinguishable from T_melt.")
    linear = -(T_melt / 6) * replaced_slope
    C = (replacement_high - replaced_Cp - linear * delta) / delta**2
    B = linear - 2 * C
    A = replaced_Cp - linear + C
    derived = dict(zip(_MELT_COEFFICIENTS, map(float, (A, B, C))))
    block = models["melt"]
    supplied = set(block) & set(_MELT_COEFFICIENTS)
    if supplied:
        if supplied != set(_MELT_COEFFICIENTS) or any(
            not np.isclose(_melt_fixed_value(block, name), derived[name], rtol=1e-12, atol=1e-12)
            for name in _MELT_COEFFICIENTS
        ):
            raise ValueError("melt.A/B/C must match the derived solid continuation.")
        derived = {name: _melt_fixed_value(block, name) for name in _MELT_COEFFICIENTS}
        A, B, C = derived.values()

    join_Cp = _melt_Cp(T_melt, T_melt, A, B, C)
    join_slope = -6 * (B + 2 * C) / T_melt
    Cp_high = persistent_Cp_high + _melt_Cp(T_high, T_melt, A, B, C)
    if not np.allclose(
        [join_Cp, join_slope, Cp_high], [replaced_Cp, replaced_slope, liquid_Cp],
        rtol=1e-10, atol=1e-10,
    ):
        raise ValueError("melt constraints cannot be met with finite, resolved coefficients.")
    return {
        "status": "derived",
        "T_melt": T_melt, "T_high": T_high, "liquid_Cp": liquid_Cp,
        "coefficients": derived,
        "replaced_Cp_at_join": replaced_Cp,
        "replaced_Cp_slope_at_join": replaced_slope,
        "persistent_Cp_at_T_high": float(persistent_Cp_high),
        "two_state_Cp_at_T_high": float(two_state_Cp_high),
        "constraint_residuals": {
            "Cp_at_join": float(join_Cp - replaced_Cp),
            "dCp_dT_at_join": float(join_slope - replaced_slope),
            "Cp_at_T_high": float(Cp_high - liquid_Cp),
        },
    }


def evaluate_fixed_heat_capacity(temperatures, models):
    """Evaluate fixed, named Cp models without fitting or writing artifacts."""
    temperatures = np.asarray(temperatures, dtype=float)

    def evaluate(T_arr, definitions):
        return _evaluate_heat_capacity([], {
            "temperature_array": T_arr, "Cp_array": np.ones_like(T_arr),
            "models": definitions,
        })

    if "melt" not in models:
        return evaluate(temperatures, models)
    continuation = _derive_melt_continuation(models)
    T_melt = continuation["T_melt"]
    upper = temperatures >= T_melt
    Cp = np.empty_like(temperatures)
    Cp[~upper] = evaluate(temperatures[~upper], models)
    persistent = {name: models[name] for name in _MELT_PERSISTENT if name in models}
    Cp[upper] = evaluate(temperatures[upper], persistent) + _melt_Cp(
        temperatures[upper], T_melt, **continuation["coefficients"],
    )
    return Cp


def _prepare_heat_capacity_data(datasets, models):
    """Sort observations and, for melt, retain the fixed solid branch only."""
    if not isinstance(datasets, pd.DataFrame):
        # Load CPM data for modeling
        df = pd.DataFrame()
        # CPM plotting
        assert len(datasets) > 0, "No datasets passed."
        for result in datasets:
            assert result["output"] == "CPM", (
                f"Can only fit CPM data, but {result['output']} was passed."
            )
            temps = result["conditions"]["T"]
            Cp = result["values"]
            this_df = pd.DataFrame(
                {
                    "temperature": temps,
                    "Cp": np.array(Cp).squeeze(),
                    "reference": result["reference"],
                }
            )
            if df.empty:
                df = this_df
            else:
                df = pd.concat([df, this_df], ignore_index=True)
    else:
        df = datasets
    df = df.sort_values("temperature")
    if "melt" in models:
        T_melt, _, _ = _melt_inputs(models, fitting=True)
        df = df.query("temperature <= @T_melt")
        if df.empty:
            raise ValueError("melt requires solid observations at or below T_melt.")
    return df, len(df)


def _prepare_heat_capacity_fit(datasets, models):
    """Prepare the unchanged legacy parameter vector, bounds, and model inputs."""
    models = deepcopy(models)
    implemented_models = [
        "bcm",
        "debye",
        "debye_quadrature",
        "einstein",
        "holzapfel",
        "linear",
        "melt",
        "offset",
        "symbolic",
        "two-state",
        "xiong",
    ]
    for model in list(models.keys()):
        if all([model not in implemented_models, "symbolic" not in model]):
            raise NotImplementedError(
                f"{model} not implemented. Options are {implemented_models}"
            )

    df, _ = _prepare_heat_capacity_data(datasets, models)
    arg_index = []
    params = []
    arg_dict = {
        "temperature_array": df["temperature"].values,
        "Cp_array": df["Cp"].values,
    }
    default_bounds = {
        "theta": (0, 2500),
        "beta": (0, 5),
        "p": (0, 1),
        "Tc": (0, 3000),
        "Tn": (0, 3000),
        "beta_1": (0, 1),
        "beta_2": (0, 1),
        "tau": (0, 3000),
        "gamma": (1e-6, 200),
        "dE0": (0, 50000),
        "dE1": (-100, 100),
        "dE2": (-100, 100),
        "alpha": (0, 1),
        "T_melt": (250, 4000),
    }
    bounds = []
    i = 0
    lattice_models = [
        name for name in ("einstein", "holzapfel", "debye") if name in models
    ]
    if len(lattice_models) > 1:
        raise ValueError(
            "Cannot specify multiple lattice models (Einstein, Holzapfel, Debye). Pick one."
        )
    if "einstein" in list(models.keys()):
        einstein_model_dict = models["einstein"]
        assert "theta" in list(einstein_model_dict.keys()), (
            "Einstein model specified without instructions for fitting theta."
        )
        # param list format: [value, fit/fix
        param_list = einstein_model_dict["theta"]
        if "fit" in param_list:
            params.append(param_list[0])
            if len(param_list) == 3:
                bounds.append(param_list[1])
            else:
                bounds.append(default_bounds["theta"])
            param_list.append(i)
            i += 1
        elif "fix" in param_list:
            pass
        else:
            raise ValueError(f"Einstein model specified, but not set correctly.")
    if "holzapfel" in list(models.keys()):
        holzapfel_model_dict = models["holzapfel"]
        assert "theta" in list(holzapfel_model_dict.keys()), (
            "Holzapfel-Debye model specified without instructions for fitting theta."
        )
        if "theta" in list(holzapfel_model_dict.keys()):
            # param list format: [value, fit/fix
            param_list = holzapfel_model_dict["theta"]
            if "fit" in param_list:
                params.append(param_list[0])
                if len(param_list) == 3:
                    bounds.append(param_list[2])
                else:
                    bounds.append(default_bounds["theta"])
                param_list.append(i)
                i += 1
            elif "fix" in param_list:
                pass  # nothing to do
            else:
                raise ValueError(
                    f"Holzapfel-Debye model specified, but not set correctly."
                )
    if "debye_quadrature" in models:
        quadrature_block(models)
        instruction = models["debye_quadrature"]["theta"]
        if not isinstance(instruction, list):
            raise ValueError("debye_quadrature fitting requires a theta instruction list.")
        if len(instruction) == 3:
            limits = instruction[1]
            if (not isinstance(limits, (list, tuple)) or len(limits) != 2
                    or any(isinstance(b, bool) or not isinstance(b, Real) for b in limits)
                    or not 0 < limits[0] <= instruction[0] <= limits[1]):
                raise ValueError("debye_quadrature requires positive ordered theta bounds containing theta.")
    if "debye" in models or "debye_quadrature" in models:
        block = models.get("debye", models.get("debye_quadrature"))
        if "theta" not in block:
            raise ValueError("Debye model requires instructions for fitting theta.")
        param_list = block["theta"]
        if len(param_list) not in (2, 3) or param_list[-1] not in ("fit", "fix"):
            raise ValueError(
                "Debye theta must be [value, 'fit' or 'fix'], optionally with bounds."
            )
        if not np.isfinite(param_list[0]) or param_list[0] <= 0:
            raise ValueError("Debye theta must be finite and positive.")
        if param_list[-1] == "fit":
            theta_bounds = param_list[1] if len(param_list) == 3 else (1e-6, 2500)
            if len(theta_bounds) != 2 or not (
                0 < theta_bounds[0] <= param_list[0] <= theta_bounds[1]
            ):
                raise ValueError(
                    "Debye theta bounds must be positive, ordered, and contain the initial theta."
                )
            params.append(param_list[0])
            bounds.append(theta_bounds)
            param_list.append(i)
            i += 1
    if "xiong" in list(models.keys()):
        xiong_model_dict = models["xiong"]
        assert all(
            [param in list(xiong_model_dict.keys()) for param in ("beta", "p")]
        ), (
            f"Xiong model requires 'beta' and 'p' parameters, you passed {list(xiong_model_dict.keys())}."
        )
        assert any(
            [param in list(xiong_model_dict.keys()) for param in ("Tc", "Tn")]
        ), (
            f"Xiong model requires 'Tc' or 'Tn', you passed {list(xiong_model_dict.keys())}."
        )
        assert not all(
            [param in list(xiong_model_dict.keys()) for param in ("Tc", "Tn")]
        ), "Cannot specify both Tc and Tn for Xiong model."
        for param in ["beta", "p", "Tc", "Tn"]:
            if param == "Tc" and not "Tc" in list(xiong_model_dict.keys()):
                continue
            elif param == "Tn" and not "Tn" in list(xiong_model_dict.keys()):
                continue
            param_list = xiong_model_dict[param]
            if "fit" in param_list:
                params.append(param_list[0])
                if len(param_list) == 3:
                    bounds.append(param_list[2])
                else:
                    bounds.append(default_bounds[param])
                param_list.append(i)
                i += 1
            elif "fix" in param_list:
                pass
            else:
                raise ValueError(
                    f"Xiong model specified, but not setup correctly for parameter [{param}]."
                )
    if "bcm" in list(models.keys()):
        bcm_dict = models["bcm"]
        for param in ["beta_1", "beta_2", "tau", "gamma", "T_melt"]:
            if param not in list(bcm_dict.keys()):
                raise ValueError(
                    f"Bent-cable model specified without parameter [{param}]."
                )
            param_list = bcm_dict[param]
            if "fit" in param_list:
                params.append(param_list[0])
                if len(param_list) == 3:
                    bounds.append(param_list[2])
                else:
                    bounds.append(default_bounds[param])
                if param == "tau":
                    bounds[-1] = (0, bcm_dict["T_melt"][0] - 300)

                param_list.append(i)
                i += 1
            elif "fix" in param_list:
                pass
            else:
                raise ValueError(
                    f"Bent-cable model specified, but no setup correctly for parameter [{param}]."
                )

    if "two-state" in list(models.keys()):
        model_dict = models["two-state"]
        parameters = _twostate_model_parameters(model_dict)
        _bind_twostate_expression(model_dict["expression"], parameters=parameters)
        # Retain the prepared compatibility cache and original optimizer ordering.
        model_dict["symbols"] = list(parameters)
        model_dict["expression"] = sp.sympify(model_dict["expression"])
        for symbol, symbol_list in parameters.items():
            if "fit" in symbol_list:
                params.append(symbol_list[0])
                if len(symbol_list) == 3:
                    bounds.append(symbol_list[1])
                else:
                    bounds.append((-np.inf, np.inf))
                symbol_list.append(i)
                i += 1
            elif "fix" in symbol_list:
                pass
            else:
                raise ValueError(
                    f"Two-state model specified, but not setup correctly for symbol {symbol}."
                )

    if "linear" in list(models.keys()):
        linear_dict = models["linear"]
        for param in ["alpha", "T_melt"]:
            if param not in list(linear_dict.keys()):
                raise ValueError(f"Linear model specified without parameter [{param}]")
            param_list = linear_dict[param]
            if "fit" in param_list:
                params.append(param_list[0])
                if len(param_list) == 3:
                    bounds.append(param_list[2])
                else:
                    bounds.append(default_bounds[param])
                param_list.append(i)
                i += 1
            elif "fix" in param_list:
                pass
            else:
                raise ValueError(f"Linear model specified but not setup correctly.")
    for symbolic_key in [key for key in list(models.keys()) if "symbolic" in key]:
        symbolic_dict = models[symbolic_key]
        if "temp_bounds" not in list(symbolic_dict.keys()):
            symbolic_dict["temp_bounds"] = (0, np.inf)
        for name, instruction in _symbolic_model_parameters(
            symbolic_dict, symbolic_key
        ).items():
            param_list = list(instruction)
            symbolic_dict[name] = param_list
            if "fit" in param_list:
                params.append(param_list[0])
                if len(param_list) == 3:
                    bounds.append(param_list[1])
                else:
                    bounds.append((-np.inf, np.inf))
                param_list.append(i)
                i += 1
            elif "fix" in param_list:
                pass
            else:
                raise ValueError(
                    f"Symbolic model not specified correctly, {symbolic_key}."
                )

    arg_dict["models"] = models
    return params, tuple(bounds), arg_dict


def _validate_heat_capacity_backend(optimizer_backend):
    if not isinstance(optimizer_backend, str) or optimizer_backend not in (
        "nelder-mead",
        "least-squares",
    ):
        raise ValueError("optimizer_backend must be 'nelder-mead' or 'least-squares'.")


@dataclass
class _HeatCapacityOptimizerResult:
    """Backend-neutral evidence plus the raw result for legacy callers only."""

    raw_result: object
    objective_value: float
    diagnostics: dict
    settings: dict | None
    parameter_scaling: dict | None = None
    backend_evidence: dict | None = None
    melt_continuation: dict | None = None


def _physical_heat_capacity_result(result, scaling):
    if scaling is None:
        return result
    for index, (model, name) in enumerate(scaling.names):
        scaling.evidence["parameters"][model][name]["optimizer_final"] = float(
            result.x[index]
        )
    result = deepcopy(result)
    result.x = scaling.to_physical(result.x)
    if "final_simplex" in result:
        vertices, values = result.final_simplex
        result.final_simplex = (scaling.to_physical(vertices), values)
    # Jacobian columns and cost-gradient components transform by dz/dx = 1/scale.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if result.get("jac") is not None:
            result.jac = np.asarray(result.jac) / scaling.scales
        if result.get("grad") is not None:
            result.grad = np.asarray(result.grad) / scaling.scales
    return result


def _run_heat_capacity_least_squares(params, bounds, arg_dict, scaling):
    """Finite-vector TRF; no penalties, dropped constraints, or automatic retries."""
    initial = np.asarray(params if scaling is None else scaling.initial, dtype=float)
    windows = np.asarray(bounds if scaling is None else scaling.bounds, dtype=float)
    if (
        not np.all(np.isfinite(initial))
        or windows.shape != (len(params), 2)
        or not np.all(windows[:, 0] < windows[:, 1])
        or not np.all((initial >= windows[:, 0]) & (initial <= windows[:, 1]))
    ):
        raise ValueError(
            "least-squares requires finite initial coefficients within strict "
            "lower < upper bounds; use 'fix' rather than equal bounds."
        )
    observed = np.asarray(arg_dict["Cp_array"])
    if observed.ndim != 1 or not observed.size or not np.all(np.isfinite(observed)):
        raise ValueError(
            "least-squares requires nonempty finite one-dimensional Cp data."
        )
    model_evaluations = 0

    def residuals(x, args):
        nonlocal model_evaluations
        physical = x if scaling is None else scaling.to_physical(x)
        if not np.all(np.isfinite(physical)):
            raise ValueError("least-squares encountered nonfinite trial coefficients.")
        model_evaluations += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                rows = _heat_capacity_residuals(physical, args)
                if np.any(rows.zero_constraint_violations):
                    raise ValueError(
                        "least-squares cannot handle a violated exact zero-observation "
                        "constraint; no row was dropped or epsilon denominator used."
                    )
                if np.any(rows.nonfinite_inputs) or not np.all(
                    np.isfinite(rows.values)
                ):
                    raise ValueError(
                        "least-squares encountered nonfinite Cp/residuals."
                    )
                if not np.isfinite(rows.norm()):
                    raise ValueError(
                        "least-squares encountered a nonfinite residual norm."
                    )
        except FloatingPointError as error:
            raise ValueError(
                "least-squares encountered nonfinite model/residual arithmetic."
            ) from error
        return rows.values

    settings = {
        "method": "trf",
        "options": {
            "jac": "2-point",
            "loss": "linear",
            "x_scale": 1.0,
            "ftol": 1e-8,
            "xtol": 1e-8,
            "gtol": 1e-8,
            "max_nfev": 100 * len(params),
        },
    }
    result = least_squares(
        residuals,
        x0=initial,
        bounds=(windows[:, 0], windows[:, 1]),
        args=(arg_dict,),
        method=settings["method"],
        **settings["options"],
    )
    reported_residuals = np.asarray(result.fun)
    if reported_residuals.shape != observed.shape:
        raise ValueError(
            "least-squares returned residuals not aligned with objective rows."
        )
    cost = None if result.get("cost") is None else float(result.cost)
    if (
        not np.all(np.isfinite(reported_residuals))
        or np.any(reported_residuals[observed == 0] != 0)
        or (cost is not None and not np.isfinite(cost))
    ):
        objective_value = np.inf
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            objective_value = np.sqrt(
                np.sum(np.square(reported_residuals[observed != 0]))
            )
    evidence = {
        "reported_cost": cost,
        "reported_residuals": reported_residuals.tolist(),
        "reported_optimality": None
        if result.get("optimality") is None
        else float(result.optimality),
        "optimality_basis": "solver_coordinates",
        "jacobian_evaluations": None
        if result.get("njev") is None
        else int(result.njev),
        "objective_conversion": "relative_residual_norm_from_reported_residuals",
    }
    diagnostics = {
        "performed": True,
        "success": bool(result.success),
        "status": None if result.get("status") is None else int(result.status),
        "message": str(result.message),
        "method": "trf",
        "iterations": None if result.get("nit") is None else int(result.nit),
        "evaluations": None if result.get("nfev") is None else int(result.nfev),
        "model_evaluations": model_evaluations,
    }
    return _HeatCapacityOptimizerResult(
        raw_result=_physical_heat_capacity_result(result, scaling),
        objective_value=float(objective_value),
        diagnostics=diagnostics,
        settings=settings,
        parameter_scaling=None if scaling is None else scaling.evidence,
        backend_evidence=evidence,
    )


def _run_heat_capacity_optimizer(
    params,
    bounds,
    arg_dict,
    *,
    optimizer_backend,
    parameter_scales=None,
):
    """Execute the selected backend without preparing data or updating models."""
    _validate_heat_capacity_backend(optimizer_backend)
    scaling = _prepare_parameter_scaling(
        params,
        bounds,
        arg_dict["models"],
        parameter_scales,
    )
    if optimizer_backend == "least-squares" and len(params) > 0:
        return _run_heat_capacity_least_squares(params, bounds, arg_dict, scaling)
    model_evaluations = 0

    def objective(x, args):
        nonlocal model_evaluations
        # Every objective call evaluates the combined Cp model exactly once.
        model_evaluations += 1
        physical = x if scaling is None else scaling.to_physical(x)
        return _fit_heat_capacity(physical, args)

    if len(params) > 0:
        settings = {
            "method": "nelder-mead",
            "options": {"adaptive": False, "maxiter": len(params) * 200},
        }
        min_fits = minimize(
            objective,
            x0=params if scaling is None else scaling.initial,
            args=arg_dict,
            bounds=bounds if scaling is None else scaling.bounds,
            **settings,
        )
        diagnostics = {
            "performed": True,
            "success": bool(min_fits.success),
            "status": None if min_fits.get("status") is None else int(min_fits.status),
            "message": str(min_fits.message),
            "method": "Nelder-Mead",
            "iterations": None if min_fits.get("nit") is None else int(min_fits.nit),
            "evaluations": None if min_fits.get("nfev") is None else int(min_fits.nfev),
        }
        objective_value = float(min_fits.fun)
        min_fits = _physical_heat_capacity_result(min_fits, scaling)
    else:
        min_fits = objective(params, arg_dict)
        settings = None
        diagnostics = {
            "performed": False,
            "success": None,
            "status": None,
            "message": "All parameters fixed; no optimization performed.",
            "method": None,
            "iterations": 0,
            "evaluations": 1,
        }
        objective_value = float(min_fits)
    diagnostics["model_evaluations"] = model_evaluations
    return _HeatCapacityOptimizerResult(
        raw_result=min_fits,
        objective_value=objective_value,
        diagnostics=diagnostics,
        settings=settings,
        parameter_scaling=None if scaling is None else scaling.evidence,
    )


def _fit_heat_capacity_result(
    datasets,
    models,
    *,
    optimizer_backend,
    parameter_scales=None,
):
    """Shared fit path; callers need not interpret a backend's raw result."""
    _validate_heat_capacity_backend(optimizer_backend)
    params, bounds, arg_dict = _prepare_heat_capacity_fit(datasets, models)
    result = _run_heat_capacity_optimizer(
        params,
        bounds,
        arg_dict,
        optimizer_backend=optimizer_backend,
        parameter_scales=parameter_scales,
    )
    min_fits = result.raw_result
    models = arg_dict["models"]
    # update the model dict to access the parameters
    for model, mdict in models.items():
        if model == "two-state":
            symbolic_parameters = _twostate_model_parameters(mdict)
        elif "symbolic" in model:
            symbolic_parameters = _symbolic_model_parameters(mdict, model)
        else:
            symbolic_parameters = None
        for param, param_list in mdict.items():
            if model == "debye_quadrature" and param == "order":
                continue
            if param == "expression":
                mdict[param] = str(mdict[param])
                continue
            if symbolic_parameters is not None and param not in symbolic_parameters:
                continue
            if isinstance(param_list, float):
                continue
            elif "fit" in param_list:
                # update the provided parameter with the fitted parameter
                if isinstance(param_list[-1], int):
                    param_list[0] = min_fits.x[param_list[-1]]
                else:
                    for j in range(len(param_list[0])):
                        param_list[0][j] = min_fits.x[param_list[-1][j]]
        if "symbolic" in model:
            symbolic_values = [
                value[0] for key, value in mdict.items() if key in symbolic_parameters
            ]
            models[model]["variable_values"] = symbolic_values
    if "melt" in models:
        if result.diagnostics["performed"] and not np.all(np.isfinite(min_fits.x)):
            result.melt_continuation = {"status": "not_derived_nonfinite_fit"}
        else:
            continuation = _derive_melt_continuation(models)
            models["melt"].update({
                name: [value, "fix"] for name, value in continuation["coefficients"].items()
            })
            result.melt_continuation = continuation
    return result, models


def fit_heat_capacity(
    datasets,
    models,
    verbose=False,
    *,
    optimizer_backend: str = "nelder-mead",
    parameter_scales=None,
):
    """Fit Cp models and return the legacy ``(raw_result, models)`` pair.

    ``optimizer_backend="nelder-mead"`` preserves the original algorithm/settings;
    ``"least-squares"`` selects bounded TRF with linear loss and finite residuals.
    Select at most one lattice model (Einstein,
    Holzapfel, or Debye). Numerical Debye uses a positive ``theta`` with ``"fit"``
    or ``"fix"`` instructions and optional positive bounds containing its initial
    value. Debye fitting and plotting do not provide a Gibbs/database export.
    Optional parameter_scales maps each effective fitted model/coefficient to a
    finite positive scale; optimization uses x/scale, while returned x and simplex
    vertices remain in physical coefficient units. None preserves the default path.
    Symbolic Cp coefficients bind by expression name, not key/free-symbol order or
    cached vectors. Constants without T are supported; free P is unsupported.
    Two-state Gibbs-difference coefficients use the same named-binding policy.
    With melt, fit only solid observations at or below fixed T_melt, then
    derive A/B/C using the finite anchor (T_high, liquid_Cp).
    """
    result, fitted = _fit_heat_capacity_result(
        datasets,
        models,
        optimizer_backend=optimizer_backend,
        parameter_scales=parameter_scales,
    )
    if verbose:
        if optimizer_backend == "least-squares" and result.diagnostics["performed"]:
            print_heat_capacity_fits(np.float64(result.objective_value), fitted)
            print(
                f"Relative residual norm: {result.objective_value:.4f} (dimensionless)"
            )
        else:
            print_heat_capacity_fits(result.raw_result, fitted)
    return result.raw_result, fitted


def print_heat_capacity_fits(min_fits, model_dict):
    # Function to print the fitted parameters.
    print("Optimized model parameters:")
    for model, values in model_dict.items():
        print(f"Model: {model}")
        if model == "two-state":
            expression = _bind_twostate_expression(
                values["expression"],
                parameters=values,
            )
            out_str = "dE: "
            out_str += str(expression)

            print(out_str)
        else:
            for param_name, param_value in values.items():
                if param_name == "expression" or (model == "debye_quadrature" and param_name == "order"):
                    print(f"{param_name}: {param_value}")
                elif param_name == "param_bounds":
                    continue
                elif all([model == "offset", isinstance(param_value, float)]):
                    continue
                elif all([model == "offset", isinstance(param_value[0], str)]):
                    print(f"{param_name}: {param_value[0]}")
                else:
                    print(f"{param_name}: {param_value[0]:4e}")
    if not isinstance(min_fits, np.float64):
        print(f"RSE: {min_fits.fun:.4f} J/mol/K")
