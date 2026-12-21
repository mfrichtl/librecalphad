"""
Functions to calculate enthalpy, entropy, and Gibbs energies derived from models for the heat capacity.
"""

from collections import OrderedDict
from collections.abc import Mapping
import math
from numbers import Real
from libreCalphad.models._twostate import _bind_twostate_expression
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycalphad import calculate, variables as v
from scipy.integrate import quad
from scipy.optimize import curve_fit, minimize
import symengine as se
import sympy as sp
from tinydb import where
import warnings

R = float(v.R)  # J/(mol K)
N = 6.02214076e23
P, T = se.symbols("P T")
VOLUME_REFERENCE_PRESSURE = 101325.0


def calculate_offset(xdata, ydata, order=0):
    def _calc_constant_offset(xdata, offset):
        return offset

    def _calc_linear_offset(xdata, m, b):
        return np.array([m * x + b for x in xdata])

    def _calc_quadratic_offset(xdata, a, b, c):
        return np.array([a * x**2 + b * x + c for x in xdata])

    def _calc_cubic_offset(xdata, a, b, c, d):
        return np.array([a * x**3 + b * x**2 + c * x + d for x in xdata])

    fits = None
    if order == 0:
        fits = curve_fit(_calc_constant_offset, xdata=xdata, ydata=ydata)
    elif order == 1:
        fits = curve_fit(_calc_linear_offset, xdata=xdata, ydata=ydata)
    elif order == 2:
        fits = curve_fit(_calc_quadratic_offset, xdata=xdata, ydata=ydata)
    elif order == 3:
        fits = curve_fit(_calc_cubic_offset, xdata=xdata, ydata=ydata)
    else:
        raise ValueError(
            f"Order {order} not implemented for calculating offset energies."
        )
    return fits


def calculate_transition_energies(
    dbf, components, phase, transition_temperature, output
):
    """
    Function to calculate the energies at a phase transition where the Cp fitting method
    needs to change. Gibbs energy expressions may need to include enthalpy and entropy
    terms carried over from the lower-temperature phase to the higher-temperature phase
    for continuity.
    """

    def _min_energy_difference(offset, args):
        dbf = args["dbf"]
        components = args["components"]
        phase = args["phase"]
        temp = args["transition_temperature"]
        output = args["output"]
        phase_1_calc = calculate(
            dbf, components, phase, T=temp - 0.001, P=101325, N=1, output=output
        )
        phase_2_calc = calculate(
            dbf, components, phase, T=temp + 0.001, P=101325, N=1, output=output
        )
        energy_1 = getattr(phase_1_calc, output).squeeze().values
        energy_2 = getattr(phase_2_calc, output).squeeze().values
        return np.abs(energy_1 - (energy_2 + offset))

    min_args = {
        "dbf": dbf,
        "components": components,
        "phase": phase,
        "transition_temperature": transition_temperature,
        "output": output,
    }
    min_fits = minimize(_min_energy_difference, x0=100, args=min_args)
    return min_fits


def volume_gibbs(molar_volume):
    """Return the linear volume contribution to Gibbs energy, in J/mol.

    Supply a positive reference-pressure molar volume in m³/mol: a scalar
    or trusted symbolic expression of T in K with coefficients already bound.
    Its molar basis is preserved. P is in Pa and the reference is 101325 Pa.
    The expression describes nonmagnetic pressure work at fixed composition
    without compression. Use it only with a baseline lacking this contribution.
    """
    volume = sp.sympify(molar_volume)
    if not isinstance(volume, sp.Expr):
        raise ValueError("Molar volume must be a scalar or a temperature expression.")
    symbols = volume.free_symbols
    if len(symbols) > 1 or any(str(symbol) != "T" for symbol in symbols):
        raise ValueError("Molar volume may depend only on T; bind other symbols first.")
    if not symbols:
        try:
            value = float(volume)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Molar volume must be positive and finite.") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Molar volume must be positive and finite.")
    volume = volume.xreplace({symbol: sp.Symbol("T") for symbol in symbols})
    return se.sympify(volume) * (v.P - VOLUME_REFERENCE_PRESSURE)


def _offset_gibbs(T_arr=0, HM=0, SM=0, ret_expr=False):
    # This handles the constants lost during integration
    ret_arr = 0
    if isinstance(HM, str):
        HM = sp.parse_expr(HM).subs("T", v.T)
    if isinstance(SM, str):
        SM = sp.parse_expr(SM).subs("T", v.T)
    if isinstance(T_arr, (int, float)) and not ret_expr:
        ret_arr = HM - SM * T_arr
    elif not ret_expr:
        ret_arr = np.array([])
        for temp in T_arr:
            gibbs = HM - SM * temp
            ret_arr = np.append(ret_arr, gibbs)
    else:
        ret_arr = HM - SM * v.T

    return ret_arr


def _symbolic_gibbs_expression(expression):
    """Prepare trusted Cp for integration with one canonical temperature symbol."""
    if expression is None:
        raise ValueError("Symbolic Gibbs evaluation requires a Cp expression.")
    expression = sp.sympify(expression)
    if any(str(symbol) == "P" for symbol in expression.free_symbols):
        raise ValueError("Symbolic Gibbs does not support pressure-dependent Cp.")
    symbols = [symbol for symbol in expression.free_symbols if str(symbol) != "T"]
    if len({str(symbol) for symbol in symbols}) != len(symbols):
        raise ValueError(
            "Symbolic Gibbs coefficient names must identify unique symbols."
        )
    # A T with assumptions is still the temperature, not a fitted coefficient.
    expression = expression.xreplace({
        symbol: sp.Symbol("T") for symbol in expression.free_symbols
        if str(symbol) == "T"
    })
    return expression, symbols


def _symbolic_gibbs_bindings(symbols, variable_values, coefficients):
    """Resolve finite coefficient values without relying on positional alignment."""
    if coefficients is not None:
        if variable_values is not None:
            raise ValueError("Supply coefficients or variable_values, not both.")
        if not isinstance(coefficients, Mapping):
            raise TypeError("Symbolic Gibbs coefficients must be a named mapping.")
        missing = [str(symbol) for symbol in symbols if str(symbol) not in coefficients]
        if missing:
            raise ValueError(f"Missing symbolic Gibbs coefficients: {sorted(missing)}.")
        values = [coefficients[str(symbol)] for symbol in symbols]
    else:
        values = [] if variable_values is None else variable_values
        if len(values) != len(symbols):
            raise ValueError(
                "variable_values must match the symbolic Gibbs coefficient count."
            )
    bindings = {}
    for symbol, value in zip(symbols, values):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(
                f"Symbolic Gibbs coefficient {symbol} must be scalar numeric."
            )
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"Symbolic Gibbs coefficient {symbol} must be finite.")
        bindings[se.sympify(symbol)] = value
    return bindings


def _symbolic_gibbs(
    T_arr, variable_values=None, Cp_expression=None, temp_bounds=None, ret_expr=False,
    *, coefficients=None,
):
    """Integrate Cp as H-T*S using named finite coefficients, without H/S offsets.

    The original positional vector is compatibility-only and follows the input's
    SymPy free-symbol order excluding T. Bounds remain lower-exclusive and
    upper-inclusive. With ret_expr=True, T_arr is a scalar branch selector, not a
    substitution temperature; outside the selected interval return zero.
    """
    Cp_expression, symbols = _symbolic_gibbs_expression(Cp_expression)
    bindings = _symbolic_gibbs_bindings(symbols, variable_values, coefficients)
    if temp_bounds is None or len(temp_bounds) != 2:
        raise ValueError("Symbolic Gibbs evaluation requires two temperature bounds.")
    enthalpy = Cp_expression.integrate(sp.Symbol("T"))
    enthalpy = se.sympify(enthalpy)
    entropy = (Cp_expression / sp.Symbol("T")).integrate(sp.Symbol("T"))
    entropy = se.sympify(entropy)
    # Substitute after integration to retain the existing antiderivative convention.
    gibbs = (enthalpy - T * entropy).subs(bindings)

    def active(temp):
        return temp > temp_bounds[0] and temp <= temp_bounds[1]

    temperatures = np.asarray(T_arr, dtype=float)
    if ret_expr:
        if temperatures.ndim != 0:
            raise ValueError(
                "ret_expr=True requires a scalar temperature branch selector."
            )
        return gibbs if active(temperatures.item()) else 0
    result = np.array([
        float(gibbs.subs({T: float(temp)})) if active(temp) else 0.
        for temp in temperatures.flat
    ]).reshape(temperatures.shape)
    return result.item() if temperatures.ndim == 0 else result


def _twostate_gibbs(
    T_arr, expression=None, symbols=None, ret_expr=False, *, coefficients=None,
    **kwargs,
):
    """Return two-state Gibbs energy (J/mol) for states of equal degeneracy.

    Supply delta_G(T) as expression, with a scalar coefficients mapping or legacy
    named keyword sequences such as a=[15000, "fix"], matching _twostate_Cp.
    symbols is retained as compatibility metadata, not coefficient authority.
    With no binding inputs or symbols, unresolved symbolic output remains supported.
    ret_expr=True ignores T_arr; otherwise evaluate a scalar or array.
    """
    expression = _bind_twostate_expression(
        expression, coefficients=coefficients, parameters=kwargs,
        allow_unbound=coefficients is None and not kwargs and symbols is None,
    )
    gibbs = -R * T * se.log(1 + se.exp(-expression / (R * T)))
    return _evaluate_twostate_energy(T_arr, gibbs, ret_expr)


def _evaluate_twostate_energy(T_arr, expression, ret_expr):
    """Share symbolic dispatch and shape-preserving evaluation across G, S, and H."""
    if ret_expr:
        return expression
    unresolved = expression.free_symbols - {T}
    if unresolved:
        names = ", ".join(sorted(str(symbol) for symbol in unresolved))
        raise ValueError(
            f"Unresolved two-state parameters: {names}. Supply symbols and parameter "
            "values, or use ret_expr=True for symbolic evaluation."
        )
    temperatures = np.asarray(T_arr, dtype=float)
    result = np.array(
        [float(expression.subs(T, float(temp))) for temp in temperatures.flat]
    ).reshape(temperatures.shape)
    return result.item() if temperatures.ndim == 0 else result


def _twostate_gibbs_from_terms(dE, coef_list):
    """Convert the legacy weighted-term input into one Gibbs-difference expression."""
    if isinstance(dE, list):
        if (
            not isinstance(coef_list, (list, tuple, np.ndarray))
            or (isinstance(coef_list, np.ndarray) and coef_list.ndim != 1)
            or len(dE) != len(coef_list)
        ):
            raise ValueError("coef_list must contain one coefficient per term in dE.")
        dE = sum(
            se.sympify(term) * se.sympify(coefficient)
            for term, coefficient in zip(dE, coef_list)
        )
    return _twostate_gibbs(None, expression=dE, ret_expr=True)


def _twostate_entropy(T_arr, dE, coef_list, ret_expr=False):
    """Return S=-dG/dT (J/mol/K) for a two-state Gibbs difference dE(T).

    dE may be a string, symbolic expression, or number. A list instead means
    sum(dE[i]*coef_list[i]); include T explicitly for temperature-dependent terms.
    Otherwise coef_list is unused. ret_expr=True ignores T_arr.
    """
    gibbs = _twostate_gibbs_from_terms(dE, coef_list)
    return _evaluate_twostate_energy(T_arr, -gibbs.diff(T), ret_expr)


def _twostate_enthalpy(T_arr, dE, coef_list, ret_expr=False):
    """Return H=G-T*dG/dT (J/mol), using the same inputs as _twostate_entropy."""
    gibbs = _twostate_gibbs_from_terms(dE, coef_list)
    return _evaluate_twostate_energy(T_arr, gibbs - T * gibbs.diff(T), ret_expr)


def _holzapfel_enthalpy(T_arr, thetaD, ret_expr=False):
    def _calc_holzapfel_enthalpy(x, thetaD):
        term0 = 3 / 8
        term1 = x / aD * x**3 / (1 + x**3 / (aD * w0))
        term2 = w1 * f1 * np.exp(-f2 / x) / (1 - np.exp(-f1 / x))
        term3 = w2 * f2 * np.exp(-f2 / x) / (1 - np.exp(-f1 / x))
        return thetaD * np.sum([term0, term1, term2, term3])

    def _sympy_holzapfel_enthalpy(x, thetaD):
        term0 = 3 / 8
        term1 = x / aD * x**3 / (1 + x**3 / (aD * w0))
        term2 = w1 * f1 * se.exp(-f2 / x) / (1 - se.exp(-f1 / x))
        term3 = w2 * f2 * se.exp(-f2 / x) / (1 - se.exp(-f1 / x))
        return thetaD * np.sum([term0, term1, term2, term3])

    if T_arr is not None:
        if isinstance(T_arr, (int, float)):
            x = T_arr / thetaD
            ret_arr = _calc_holzapfel_enthalpy(x, thetaD)
        else:
            ret_arr = np.array([])
            for temp in T_arr:
                x = temp / thetaD
                H_holzapfel = _calc_holzapfel_enthalpy(x, thetaD)
                ret_arr = np.append(ret_arr, H_holzapfel)
    elif ret_expr:
        x = v.T / thetaD
        ret_arr = _sympy_holzapfel_enthalpy(x, thetaD)
    return ret_arr


def _holzapfel_entropy(T_arr, thetaD, ret_expr=False):
    def _calc_holzapfel_entropy(x, thetaD):
        term1 = w0 / 3 * np.log(1 + x**3 / (aD * w0))
        term2 = 1 / aD * x**3 / (1 + x**3 / (aD * w0))
        term3 = -w1 * np.log(1 - np.exp(-f1 / x))
        term4 = w1 * f1 / x * np.exp(-f1 / x) / (1 - np.exp(-f1 / x))
        term5 = -w2 * np.log(1 - np.exp(-f2 / x))
        term6 = w2 * f2 / x * np.exp(-f2 / x) / (1 - np.exp(-f2 / x))
        return np.sum([term1, term2, term3, term4, term5, term6])

    def _sympy_holzapfel_entropy(x, thetaD):
        term1 = w0 / 3 * se.log(1 + x**3 / (aD * w0))
        term2 = 1 / aD * x**3 / (1 + x**3 / (aD * w0))
        term3 = -w1 * se.log(1 - se.exp(-f1 / x))
        term4 = w1 * f1 / x * se.exp(-f1 / x) / (1 - se.exp(-f1 / x))
        term5 = -w2 * se.log(1 - se.exp(-f2 / x))
        term6 = w2 * f2 / x * se.exp(-f2 / x) / (1 - se.exp(-f2 / x))
        return np.sum([term1, term2, term3, term4, term5, term6])

    if T_arr is not None:
        if isinstance(T_arr, (int, float)):
            x = T_arr / thetaD
            ret_arr = _calc_holzapfel_entropy(x, thetaD)
        else:
            ret_arr = np.array([])
            for temp in T_arr:
                x = temp / thetaD
                S_holzapfel = _calc_holzapfel_entropy(x, thetaD)
                ret_arr = np.append(ret_arr, S_holzapfel)
    elif ret_expr:
        x = v.T / thetaD
        ret_arr = _sympy_holzapfel_entropy(x, thetaD)
    return ret_arr


def _holzapfel_gibbs(T_arr, thetaD, ret_expr=False):
    if not ret_expr:
        return (
            3
            * R
            * (
                _holzapfel_enthalpy(T_arr, thetaD, ret_expr)
                - T_arr * _holzapfel_entropy(T_arr, thetaD, ret_expr)
            )
        )
    else:
        return (
            3
            * R
            * (
                _holzapfel_enthalpy(T_arr, thetaD, ret_expr)
                - v.T * _holzapfel_entropy(T_arr, thetaD, ret_expr)
            )
        )


def _melt_gibbs(T_melt, A, B, C):
    """Chen–Sundman Eq. (5) without its affine integration constants."""
    return (A * v.T - A * v.T * se.log(v.T)
            - B / 30 * (T_melt**6) * v.T**-5
            - C / 132 * (T_melt**12) * v.T**-11)


def _linear_enthalpy(T_arr, alpha, T_melt, ret_expr):
    ah = alpha / 2
    if isinstance(T_arr, (int, float)) and not ret_expr:
        if T_arr <= T_melt:
            ret_arr = ah * T_arr**2
        else:
            ret_arr = 0
    elif not ret_expr:
        ret_arr = np.array([])
        for temp in T_arr:
            if temp <= T_melt:
                enthalpy = aH * temp**2
            else:
                enthalpy = 0
            ret_arr = np.append(ret_arr, enthalpy)
    else:  # want symengine expression
        if T_arr <= T_melt:
            return ah * v.T**2
        else:
            return 0

    return ret_arr


def _linear_entropy(T_arr, alpha, T_melt, ret_expr):
    if isinstance(T_arr, (int, float)) and not ret_expr:
        if T_arr <= T_melt:
            ret_arr = alpha * T_arr
        else:
            ret_arr = 0
    elif not ret_expr:
        ret_arr = np.array([])
        for temp in T_arr:
            if temp <= T_melt:
                entropy = alpha * temp
            else:
                entropy = 0
            ret_arr = np.append(ret_arr, entropy)
    else:  # symengine expression
        if T_arr <= T_melt:
            return alpha * v.T
        else:
            return 0
    return ret_arr


def _linear_gibbs(T_arr=0, alpha=0, T_melt=0, ret_expr=False):
    if isinstance(T_arr, (int, float)) and not ret_expr:
        ret_arr = _linear_enthalpy(
            T_arr, alpha, T_melt, ret_expr
        ) - T_arr * _linear_entropy(T_arr, alpha, T_melt, ret_expr)
    elif not ret_expr:
        ret_arr = np.array([])
        for temp in T_arr:
            gibbs = _linear_enthalpy(
                temp, alpha, T_melt, ret_expr
            ) - temp * _linear_entropy(temp, alpha, T_melt, ret_expr)
            ret_arr = np.append(ret_arr, gibbs)
    else:  # want symengine expression
        return _linear_enthalpy(T_arr, alpha, T_melt, ret_expr) - v.T * _linear_entropy(
            T_arr, alpha, T_melt, ret_expr
        )
    return ret_arr


def _bent_cable_enthalpy(T_arr, beta_1, beta_2, tau, gamma, T_melt, ret_expr=False):
    a2h = -beta_2 / (12 * gamma) * (tau - gamma) ** 3
    a3h = beta_2 / 2 * (gamma**2 / 3 + tau**2)
    c1h = beta_1 / 2
    c2h = beta_1 / 2 - beta_2 / (4 * gamma) * (tau - gamma)
    c3h = (beta_1 + beta_2) / 2
    b2h = beta_2 / (4 * gamma) * (tau - gamma) ** 2
    b3h = -beta_2 * tau
    d2h = beta_2 / (12 * gamma)

    def _calc_bcm_enthalpy(temp, c1h, a2h, b2h, c2h, d2h, a3h, b3h, c3h):
        if temp < tau - gamma:
            return c1h * temp**2
        elif all([temp >= tau - gamma, temp <= tau + gamma]):
            return a2h + b2h * temp + c2h * temp**2 + d2h * temp**3
        else:
            return a3h + b3h * temp + c3h * temp**2

    def _sympy_bcm_enthalpy(temp, c1h, a2h, b2h, c2h, d2h, a3h, b3h, c3h):
        if temp < tau - gamma:
            return c1h * v.T**2
        elif all([temp >= tau - gamma, temp <= tau + gamma]):
            return a2h + b2h * v.T + c2h * v.T**2 + d2h * v.T**3
        else:
            return a3h + b3h * v.T + c3h * v.T**2

    if isinstance(T_arr, (int, float)) and not ret_expr:
        ret_arr = _calc_bcm_enthalpy(T_arr, c1h, a2h, b2h, c2h, d2h, a3h, b3h, c3h)
    elif not ret_expr:
        ret_arr = np.array([])
        for temp in T_arr:
            H_bcm = _calc_bcm_enthalpy(temp, c1h, a2h, b2h, c2h, d2h, a3h, b3h, c3h)
            ret_arr = np.append(ret_arr, H_bcm)
    elif isinstance(T_arr, (int, float)) and ret_expr:
        ret_arr = _sympy_bcm_enthalpy(T_arr, c1h, a2h, b2h, c2h, d2h, a3h, b3h, c3h)
    return ret_arr


def _bent_cable_entropy(T_arr, beta_1, beta_2, tau, gamma, T_melt, ret_expr=False):
    c1s = beta_1
    b2s = (tau - gamma) ** 2 * (
        3 / 8 * beta_2 / gamma - beta_2 / (4 * gamma) * np.log(tau - gamma)
    )
    b3s = -3 * beta_2 * tau / 2 - beta_2 / (4 * gamma) * (
        (tau - gamma) ** 2 * np.log(tau - gamma)
        - (tau + gamma) ** 2 * np.log(tau + gamma)
    )
    c2s = beta_1 - (beta_2 * (tau - gamma)) / (2 * gamma)
    c3s = beta_1 + beta_2
    d2s = beta_2 / (8 * gamma)
    e2s = beta_2 / (4 * gamma) * (tau - gamma) ** 2
    e3s = -beta_2 * tau

    def _calc_bcm_entropy(temp, c1s, b2s, b3s, c2s, c3s, d2s, e2s, e3s, T_melt):
        if temp < tau - gamma:
            res = c1s * temp**2
        elif all([temp >= tau - gamma, temp <= tau + gamma]):
            res = b2s * temp + c2s * temp**2 + d2s * temp**3 + e2s * temp * np.log(temp)
        elif all([temp > tau + gamma, temp < T_melt]):
            res = b3s * temp + c3s * temp**2 + e3s * temp * np.log(temp)
        else:
            res = 0
        return res / temp

    def _sympy_bcm_entropy(temp, c1s, b2s, b3s, c2s, c3s, d2s, e2s, e3s, T_melt):
        b2s = (tau - gamma) ** 2 * (
            3 / 8 * beta_2 / gamma - beta_2 / (4 * gamma) * se.log(tau - gamma)
        )
        b3s = -3 * beta_2 * tau / 2 - beta_2 / (4 * gamma) * (
            (tau - gamma) ** 2 * se.log(tau - gamma)
            - (tau + gamma) ** 2 * se.log(tau + gamma)
        )
        if temp < tau - gamma:
            res = c1s * v.T**2
        elif all([temp >= tau - gamma, temp <= tau + gamma]):
            res = b2s * v.T + c2s * v.T**2 + d2s * v.T**3 + e2s * v.T * se.log(v.T)
        elif all([temp > tau + gamma, temp < T_melt]):
            res = b3s * v.T + c3s * v.T**2 + e3s * v.T * se.log(v.T)
        else:
            res = 0
        return res / v.T

    if isinstance(T_arr, (int, float)) and not ret_expr:
        ret_arr = _calc_bcm_entropy(
            T_arr, c1s, b2s, b3s, c2s, c3s, d2s, e2s, e3s, T_melt
        )
    elif not ret_expr:
        ret_arr = np.array([])
        for temp in T_arr:
            S_bcm = _calc_bcm_entropy(
                temp, c1s, b2s, b3s, c2s, c3s, d2s, e2s, e3s, T_melt
            )
            ret_arr = np.append(ret_arr, S_bcm)
    elif isinstance(T_arr, (int, float)) and ret_expr:
        ret_arr = _sympy_bcm_entropy(
            T_arr, c1s, b2s, b3s, c2s, c3s, d2s, e2s, e3s, T_melt
        )
    return ret_arr


def _bent_cable_gibbs(
    T_arr=0, beta_1=0, beta_2=0, tau=0, gamma=0, T_melt=0, ret_expr=False
):
    if not ret_expr:
        res = _bent_cable_enthalpy(
            T_arr, beta_1, beta_2, tau, gamma, T_melt, ret_expr
        ) - T_arr * _bent_cable_entropy(
            T_arr, beta_1, beta_2, tau, gamma, T_melt, ret_expr
        )
    else:
        res = _bent_cable_enthalpy(
            T_arr, beta_1, beta_2, tau, gamma, T_melt, ret_expr
        ) - v.T * _bent_cable_entropy(
            T_arr, beta_1, beta_2, tau, gamma, T_melt, ret_expr
        )
    return res


def _einstein_entropy(temp, theta):
    """Return molar Einstein entropy (J/mol/K), with S(0)=0.

    Use decaying exponentials to avoid hyperbolic-function overflow at low T.
    Temperatures may be a scalar or array; theta must be finite and positive.
    """
    theta = float(theta)
    if not np.isfinite(theta) or theta <= 0:
        raise ValueError("Einstein theta must be finite and positive.")
    temperatures = np.asarray(temp, dtype=float)
    if not np.all(np.isfinite(temperatures)) or np.any(temperatures < 0):
        raise ValueError("Einstein temperatures must be finite and nonnegative.")
    entropy = np.zeros_like(temperatures)
    positive = temperatures > 0
    ratio = theta / temperatures[positive]
    decay = np.exp(-ratio)
    denominator = -np.expm1(-ratio)
    thermal_log = np.log(denominator)
    # Preserve the exponentially small entropy when 1-exp(-ratio) rounds to 1.
    cold = ratio > 1
    thermal_log[cold] = np.log1p(-decay[cold])
    entropy[positive] = 3 * R * (ratio * decay / denominator - thermal_log)
    return entropy.item() if temperatures.ndim == 0 else entropy


def _einstein_gibbs(temp, theta):
    # Chen and Sundman
    return 3 / 2 * R * theta + 3 * R * temp * np.log(1 - np.exp(-theta / temp))


def _debye_thermodynamics(T_arr, theta, ret_expr):
    """Return Debye enthalpy, entropy, and Gibbs energy with zero-point energy."""
    if ret_expr:
        theta = sp.sympify(theta)
        if theta.is_positive is False or theta.is_finite is False or (
            theta.is_number and theta.is_positive is not True
        ):
            raise ValueError("Debye theta must be finite and positive.")
        temperature = sp.Symbol("T")
        x = sp.Dummy("x")
        ratio = theta / temperature
        debye_function = 3 / ratio**3 * sp.Integral(
            x**3 / (sp.exp(x) - 1), (x, 0, ratio)
        )
        gas_constant = sp.Float(R)
        zero_point = sp.Rational(9, 8) * gas_constant * theta
        thermal_log = sp.log(1 - sp.exp(-ratio))
        enthalpy = zero_point + 3 * gas_constant * temperature * debye_function
        entropy = gas_constant * (4 * debye_function - 3 * thermal_log)
        gibbs = zero_point + gas_constant * temperature * (
            3 * thermal_log - debye_function
        )
        return tuple(
            sp.Piecewise(
                (zero_limit, sp.Eq(temperature, 0)),
                (expression, temperature > 0),
                (sp.nan, True),
            )
            for expression, zero_limit in (
                (enthalpy, zero_point),
                (entropy, 0),
                (gibbs, zero_point),
            )
        )

    theta = float(theta)
    if not np.isfinite(theta) or theta <= 0:
        raise ValueError("Debye theta must be finite and positive.")
    temperatures = np.asarray(T_arr, dtype=float)
    if not np.all(np.isfinite(temperatures)) or np.any(temperatures < 0):
        raise ValueError("Debye temperatures must be finite and nonnegative.")
    zero_point = 9 * R * theta / 8

    def _integrand(x):
        if x == 0:
            return 0
        return x**3 * np.exp(-x) / -np.expm1(-x)

    def _calculate(temp):
        if temp == 0:
            return zero_point, 0.0, zero_point
        ratio = theta / temp
        # Resolve the populated part of the spectrum even when theta/T is large.
        points = [point for point in (1, 10, 100) if point < ratio]
        integral = quad(_integrand, 0, ratio, points=points)[0]
        debye_function = 3 * (temp / theta) ** 3 * integral
        thermal_log = np.log(-np.expm1(-ratio))
        enthalpy = zero_point + 3 * R * temp * debye_function
        entropy = R * (4 * debye_function - 3 * thermal_log)
        gibbs = zero_point + R * temp * (3 * thermal_log - debye_function)
        return enthalpy, entropy, gibbs

    values = [_calculate(float(temp)) for temp in temperatures.flat]
    result = tuple(
        np.array([row[index] for row in values]).reshape(temperatures.shape)
        for index in range(3)
    )
    if temperatures.ndim == 0:
        return tuple(value.item() for value in result)
    return result


def _debye_enthalpy(T_arr, theta, ret_expr=False):
    """Return molar Debye enthalpy (J/mol), including 9*R*theta/8 at zero K.

    With ret_expr=True, return an exact SymPy expression in T instead of evaluating
    T_arr. Numeric theta must be positive; symbolic theta is assumed positive.
    """
    return _debye_thermodynamics(T_arr, theta, ret_expr)[0]


def _debye_entropy(T_arr, theta, ret_expr=False):
    """Return molar Debye entropy (J/mol/K), with S(0)=0.

    With ret_expr=True, return an exact SymPy expression in T instead of evaluating
    T_arr. Numeric theta must be positive; symbolic theta is assumed positive.
    """
    return _debye_thermodynamics(T_arr, theta, ret_expr)[1]


def _debye_gibbs(T_arr, theta, ret_expr=False):
    """Return molar Debye Gibbs energy (J/mol), including zero-point energy.

    For y=theta/T and D3(y)=3/y**3*Integral(x**3/(exp(x)-1), (x, 0, y)),
    G=9*R*theta/8 + R*T*(3*log(1-exp(-y))-D3(y)). This uses the same fixed-theta
    lattice model as _debye_Cp; no thermal-expansion or Cp-Cv correction is added.

    With ret_expr=True, return an exact SymPy integral expression in T, ignoring
    T_arr. It is not compilable by the current pycalphad/SymEngine LLVM backend.
    Enthalpy/entropy reference constants may be added separately as H0-T*S0.
    """
    return _debye_thermodynamics(T_arr, theta, ret_expr)[2]


def _xiong_enthalpy(T_arr, beta, p, Tc):
    """Return magnetic enthalpy (J/mol) relative to the magnetic ground state."""
    return _xiong_gibbs(T_arr, beta, p, Tc) + T_arr * _xiong_entropy(T_arr, beta, p, Tc)


def _xiong_entropy(T_arr, beta, p, Tc):
    """Return magnetic entropy (J/mol/K), with S(0)=0 and S=-dG/dT.

    Differentiate the ground-state-referenced Gibbs branches at fixed beta, p,
    and Tc. The constant R*log(beta+1) contributes only above Tc.
    """
    tau = np.asarray(T_arr, dtype=float) / Tc
    denominator = 0.33471979 + 0.49649686 * (1 / p - 1)
    amplitude = R * np.log1p(np.maximum(beta, 0))
    entropy = np.empty_like(tau)
    low = tau <= 1
    x = tau[low]
    coefficient = 0.63570895 * (1 / p - 1)
    entropy[low] = 2 * amplitude * coefficient / denominator * (
        x**3 / 3 + x**9 / 27 + x**15 / 75 + x**21 / 147
    )
    x = tau[~low]
    entropy[~low] = amplitude * (
        1
        - 2 / denominator
        * (x**-7 / 7 + x**-21 / 63 + x**-35 / 175 + x**-49 / 343)
    )
    return entropy.item() if tau.ndim == 0 else entropy


def _xiong_gibbs(T_arr, beta, p, Tc, ret_expr=False):
    """Return magnetic Gibbs energy (J/mol) relative to the magnetic ground state.

    Use Xiong et al. (2012), Eq. 13, as corrected in pycalphad #752:
    include tau**21 inside the low-temperature multiplier and give
    non-positive magnetic moments zero contribution. Apply
    G_ground=G_native-G_native(0)-T*G_native'(0), using positive-side limits.
    The affine terms cancel below Tc; only the high-temperature branch keeps
    the disordering term. This reference gives G(0)=H(0)=S(0)=0 and does not
    affect branchwise Cp.
    Preserve native branch mismatches at Tc; these are not solely rounding
    errors. No continuity correction or transition latent heat is inferred.

    With ret_expr=True, T_arr selects the branch of the expression in v.T.
    """
    denominator = 0.33471979 + 0.49649686 * (1 / p - 1)
    coefficient = 0.63570895 * (1 / p - 1)

    def gibbs(temp, low, amplitude):
        tau = temp / Tc
        if low:
            series = coefficient * (
                tau**3 / 6 + tau**9 / 135 + tau**15 / 600 + tau**21 / 1617
            )
            return -amplitude * temp / denominator * series
        series = tau**-7 / 21 + tau**-21 / 630 + tau**-35 / 2975 + tau**-49 / 8232
        return -amplitude * (
            temp / denominator * series + temp - 0.38438376 * Tc / (p * denominator)
        )

    if ret_expr:
        effective_beta = se.Piecewise((beta, beta > 0), (0, True))
        return gibbs(v.T, T_arr <= Tc, R * se.log(1 + effective_beta))
    amplitude = R * np.log1p(np.maximum(beta, 0))
    if np.isscalar(T_arr):
        return gibbs(T_arr, T_arr <= Tc, amplitude)
    return np.array([gibbs(temp, temp <= Tc, amplitude) for temp in T_arr])


def _weighted_einstein_reference(model):
    """Build the thermal Gibbs term for explicitly weighted Einstein modes."""
    if not isinstance(model, Mapping) or set(model) != {"theta", "weights"}:
        raise ValueError("Weighted Einstein export requires theta and weights.")
    theta, weights = model["theta"], model["weights"]
    if (
        not isinstance(theta, (list, tuple))
        or not isinstance(weights, (list, tuple))
        or not theta or len(theta) != len(weights)
    ):
        raise ValueError("Weighted Einstein theta and weights must be aligned sequences.")
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
        or not math.isfinite(value) or value <= 0
        for value in (*theta, *weights)
    ):
        raise ValueError("Weighted Einstein theta and weights must be positive and finite.")
    if any(weight > 1 for weight in weights) or not math.isclose(
        math.fsum(weights), 1., rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("Weighted Einstein weights must sum to one without rescaling.")
    return 3 * R * v.T * sum(
        float(weight) * se.log(1 - se.exp(-float(mode) / v.T))
        for mode, weight in zip(theta, weights)
    )


def _quartic_crossover_reference(model):
    """Integrate a*T + b*T**4/(1+(T/Ts)**4) with zero thermal H and S limits."""
    if not isinstance(model, Mapping) or set(model) != {"a", "b", "Ts"}:
        raise ValueError("Quartic crossover export requires named scalars a, b, and Ts.")
    a, b, ts = (model[key] for key in ("a", "b", "Ts"))
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
           or not math.isfinite(value) for value in (a, b, ts)) or ts <= 0:
        raise ValueError("Quartic crossover requires finite a and b and positive finite Ts.")
    a, b, ts = map(float, (a, b, ts))
    try:
        amplitude = b * ts**4 if b else 0.
        enthalpy_scale = amplitude * ts
        inverse_ts = 1 / ts
    except OverflowError as exc:
        raise ValueError("Quartic crossover scales must be representable.") from exc
    if (not all(map(math.isfinite, (amplitude, enthalpy_scale, inverse_ts)))
            or (b != 0 and (amplitude == 0 or enthalpy_scale == 0))):
        raise ValueError("Quartic crossover scales must be representable.")
    if not b:
        return -a * v.T**2 / 2
    x = v.T / ts
    z = se.sqrt(2) * x
    # The two positive quadratics and principal real arctangents give
    # integral_0^x du/(1+u**4), without complex roots or branch corrections.
    primitive = (
        se.log((x*x + z + 1) / (x*x - z + 1)) / (4 * se.sqrt(2))
        + (se.atan(z + 1) + se.atan(z - 1)) / (2 * se.sqrt(2))
    )
    return (-a * v.T**2 / 2 + enthalpy_scale * (x - primitive)
            - v.T * (amplitude / 4) * se.log(1 + x**4))


def _acoustic_einstein_reference(block, offset):
    """Integrate the fixed acoustic–Einstein Cp recipe on its positive-T branch."""
    names = ("a", "b", "c", "k", "v", "w")
    if not isinstance(block, Mapping) or set(block) != set(names):
        raise ValueError("Acoustic–Einstein export requires named scalars a, b, c, k, v, w.")

    def finite(value):
        return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
                and math.isfinite(value))

    if not all(finite(block[name]) for name in names):
        raise ValueError("Acoustic–Einstein coefficients must be finite scalars.")
    a, b, c, k, weight, w = (float(block[name]) for name in names)
    b_k, c_k = 1000 * b, 1000 * c
    if not (a > 0 and 0 < b_k < c_k and k >= 0 and 0 <= weight <= 1 and 0 <= w <= 1):
        raise ValueError("Require positive ordered modes, nonnegative k, and weights in [0, 1].")
    a2 = a * a
    three_r = 3 * R
    amplitude = three_r * 1000
    if not (a2 > 0 and all(map(math.isfinite, (a2, 1 / a, c_k, amplitude * k)))):
        raise ValueError("Acoustic–Einstein scales must be representable.")
    if not isinstance(offset, Mapping) or set(offset) - {"HM", "SM"}:
        raise ValueError("Acoustic–Einstein offsets must be named HM and SM.")
    for values in offset.values():
        if not isinstance(values, (tuple, list)) or not values or not finite(values[0]):
            raise ValueError("Acoustic–Einstein offsets require finite value sequences.")
    h = float(offset.get("HM", [0.])[0])
    s = float(offset.get("SM", [0.])[0])

    # x = T / (1000 K). Integrate Cp and Cp/T from zero; do not add
    # oscillator zero-point energy or native THETA terms.
    x, x2 = 0.001 * v.T, 1e-6 * v.T**2.0
    r = (x2 + a2)**0.5
    acoustic = amplitude * w * (2.0*(r-a) - x*se.log((x+r)/a))
    # XML serializes numeric coefficients inside the exponent to 15 decimal
    # significant digits; use that representation to preserve exact exponent keys.
    bt, ct = (float(format(-mode, ".15g")) for mode in (b_k, c_k))
    e = se.RealDouble(math.e)
    optical = three_r * v.T * (1-w) * (
        weight*se.log(1.0-1.0*e**(bt*v.T**(-1.0))) +
        (1-weight)*se.log(1.0-1.0*e**(ct*v.T**(-1.0))))
    logpart = (se.log(1.0+x) - se.log(x2-x+1.0)/2.0)/3.0
    inv_sqrt3 = 1 / math.sqrt(3)
    anglepart = (se.atan((2.0*x-1.0)*inv_sqrt3) + math.pi/6) * inv_sqrt3
    # Primitives from zero of 1/(1+x³) and x/(1+x³), respectively.
    first, moment = logpart + anglepart, -logpart + anglepart
    empirical = amplitude * k * (-x2/2.0 - 1.0*moment + x*first)
    return se.Piecewise(
        (h - s*v.T + acoustic + optical + empirical,
         se.And(v.T >= 0.0, v.T < 10000.0)),
        (0, True),
    )


def _monatomic_partition_reference(block, offset):
    """Build ideal monatomic translational and discrete electronic Gibbs energy."""
    if not isinstance(block, Mapping) or set(block) != {"theta_K", "degeneracy", "T_ref_K"}:
        raise ValueError("Monatomic partition export requires theta_K, degeneracy, and T_ref_K.")

    def finite(value):
        return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
                and math.isfinite(value))

    theta, g, tref = (block[key] for key in ("theta_K", "degeneracy", "T_ref_K"))
    if (not isinstance(theta, (tuple, list)) or not isinstance(g, (tuple, list))
            or not theta or len(theta) != len(g)):
        raise ValueError("Monatomic partition levels and degeneracies must be aligned sequences.")
    if (not all(finite(t) for t in theta) or theta[0] != 0
            or any(left >= right for left, right in zip(theta, theta[1:]))):
        raise ValueError("Monatomic partition levels must be finite and ordered from zero.")
    if not all(finite(n) and n > 0 and n == int(n) for n in g):
        raise ValueError("Monatomic partition degeneracies must be positive integers.")
    if not finite(tref) or tref <= 0:
        raise ValueError("Monatomic partition T_ref_K must be positive and finite.")
    if not isinstance(offset, Mapping) or set(offset) - {"HM", "SM"}:
        raise ValueError("Monatomic partition offsets must be named HM and SM.")
    if any(not isinstance(values, (tuple, list)) or not values or not finite(values[0])
           for values in offset.values()):
        raise ValueError("Monatomic partition offsets require finite value sequences.")
    h = float(offset.get("HM", [0.])[0])
    s = float(offset.get("SM", [0.])[0])

    # Use the numeric exponential base and exponent representation carried by XML.
    e = se.RealDouble(math.e)
    z = float(g[0]) + sum(
        float(n) * e**(float(format(-level, ".15g")) * v.T**(-1.0))
        for level, n in zip(theta[1:], g[1:])
    )
    gibbs = (
        2.5 * R * v.T * (1.0 + math.log(tref) - se.log(v.T))
        - R * v.T * se.log(z) + h - s * v.T
    )
    return se.Piecewise(
        (gibbs, se.And(v.T >= 0.0, v.T < 10000.0)),
        (0, True),
    )


def create_espei_custom_refstate_stable(model_dict):
    """
    This function generates the endmember lattice stabilities based on the heat capacity fitting data.
    Pycalphad currently implements the Einstein model, so using the Holzapfel approximation requires
    incorporating it into the pycalphad base model. The Xiong model is also implemented in pycalphad
    and does not need to be explicitly included in the expression.

    Below melting, the custom reference state supplies the remaining Gibbs contributions.
    Above the Chen–Sundman join it replaces the symbolic solid Cp terms,
    matching enthalpy and entropy at T_melt. Native THETA, Xiong and GD
    terms must be supplied separately and are retained on both branches.
    Currently, for the best accuracy you should fit it using the Einstein model instead of Holzapfel.

    Symbolic Cp terms use named coefficient sequence values, not optimizer indices
    or symbols/variable_values caches. Expressions may be strings, SymPy, or
    SymEngine objects. Explicit temperature bounds remain required.

    ``debye_quadrature`` expands one theta and fixed order into a thermal
    Gibbs sum on both sides of a melt join, with no native THETA or ZPE.
    An explicit ``weighted_einstein`` registry block supplies positive mode
    temperatures and normalized weights for a thermal-only registry term.
    It creates no native THETA and adds no zero-point energy.
    Its optional ``quartic_crossover`` block replaces symbolic Cp terms with
    the real analytic crossover contribution over the same positive-T window.
    ``acoustic_einstein`` integrates the fixed acoustic–Einstein Cp recipe
    separately, with only an optional affine offset.
    ``monatomic_partition`` builds ideal monatomic translational and electronic
    Gibbs energy with an optional affine offset. It does not model pressure or
    assemble a vapor with multiple species.

    TODO: Incorporate Holzapfel approximation into pycalphad.
    """
    quadrature = None
    if "debye_quadrature" in model_dict:
        from libreCalphad.models.debye_quadrature import debye_quadrature_modes, quadrature_block

        modes = debye_quadrature_modes(*quadrature_block(model_dict))
        quadrature = _weighted_einstein_reference(modes)
    melt = None
    if "melt" in model_dict:
        from libreCalphad.models.heat_capacity import (
            _derive_melt_continuation, _melt_fixed_value,
        )

        # The detached registry can carry the anchor contribution as a scalar
        # when the entire Gibbs difference is stored only in the native GD.
        block = model_dict["melt"]
        native_gd_Cp = 0.
        if isinstance(block, Mapping) and "native_GD_Cp_at_T_high" in block:
            if "two-state" in model_dict or not {"A", "B", "C"} <= block.keys():
                raise ValueError("A native-only GD anchor requires frozen A/B/C and no two-state block.")
            native_gd_Cp = _melt_fixed_value(block, "native_GD_Cp_at_T_high")
            model_dict = {**model_dict, "melt": {
                key: value for key, value in block.items() if key != "native_GD_Cp_at_T_high"
            }}
        melt = _derive_melt_continuation(model_dict, native_gd_Cp_at_T_high=native_gd_Cp)
        if melt["T_high"] >= 10000:
            raise ValueError("melt Gibbs export requires T_high below the 10000 K native window.")
        for name, values in model_dict.get("offset", {}).items():
            if name in ("HM", "SM", "enthalpy", "entropy") and (
                not isinstance(values, (list, tuple, np.ndarray)) or len(values) == 0
                or not isinstance(values[0], Real) or not math.isfinite(values[0])
            ):
                raise ValueError("melt Gibbs export requires finite affine offsets.")
    if "monatomic_partition" in model_dict:
        if set(model_dict) - {"monatomic_partition", "offset"}:
            raise ValueError("Monatomic partition export allows only an optional affine offset.")
        return _monatomic_partition_reference(
            model_dict["monatomic_partition"], model_dict.get("offset", {}),
        )
    if "debye" in model_dict:
        raise NotImplementedError(
            "Debye Gibbs reference-state export is not implemented for pycalphad. "
            "Exact numerical and SymPy Debye energies are available, but their "
            "integrals cannot be compiled by the current SymEngine LLVM backend."
        )
    if "acoustic_einstein" in model_dict:
        if set(model_dict) - {"acoustic_einstein", "offset"}:
            raise ValueError("Acoustic–Einstein export allows only an optional affine offset.")
        return _acoustic_einstein_reference(
            model_dict["acoustic_einstein"], model_dict.get("offset", {}),
        )
    weighted_einstein = None
    crossover = None
    if "quartic_crossover" in model_dict:
        if "weighted_einstein" not in model_dict or set(model_dict) - {
            "weighted_einstein", "quartic_crossover", "offset",
        }:
            raise ValueError(
                "Quartic crossover export requires weighted Einstein modes and "
                "allows only an optional affine offset as an additional term."
            )
        crossover = _quartic_crossover_reference(model_dict["quartic_crossover"])
    if "weighted_einstein" in model_dict:
        if any(
            key not in ("weighted_einstein", "quartic_crossover", "offset")
            and not key.startswith("symbolic")
            for key in model_dict
        ):
            raise ValueError(
                "Weighted Einstein export supports only symbolic and affine "
                "companion terms, not a native Einstein or melting model."
            )
        weighted_einstein = _weighted_einstein_reference(model_dict["weighted_einstein"])
    critical_temperatures = [0]
    if "bcm" in list(model_dict.keys()):
        bcm_dict = model_dict["bcm"]
        bcm_kwargs = {"ret_expr": True}
        for kwarg, value in bcm_dict.items():
            bcm_kwargs[kwarg] = value[0]
        tau = bcm_dict["tau"][0]
        gamma = bcm_dict["gamma"][0]
        critical_temperatures.append(tau - gamma)
        critical_temperatures.append(tau + gamma)
    if "linear" in list(model_dict.keys()):
        linear_kwargs = {"ret_expr": True}
        for kwarg, value in model_dict["linear"].items():
            linear_kwargs[kwarg] = value[0]
        if "T_melt" in list(model_dict["linear"].keys()):
            if model_dict["linear"]["T_melt"][0] not in critical_temperatures:
                critical_temperatures.append(model_dict["linear"]["T_melt"][0])
    if "offset" in list(model_dict.keys()):
        offset_kwargs = {"ret_expr": True}
        for kwarg, value in model_dict["offset"].items():
            if not isinstance(value, float):
                offset_param = {"enthalpy": "HM", "entropy": "SM"}.get(kwarg, kwarg)
                offset_kwargs[offset_param] = value[0]
    symbolic_terms = []
    for symbolic_model in [
        model for model in list(model_dict.keys()) if "symbolic" in model
    ]:
        symbolic_dict = model_dict[symbolic_model]
        expression, symbols = _symbolic_gibbs_expression(symbolic_dict["expression"])
        coefficients = {}
        for symbol in symbols:
            name = str(symbol)
            if name not in symbolic_dict:
                raise ValueError(
                    f"{symbolic_model}.{name} requires a named coefficient."
                )
            values = symbolic_dict[name]
            if (not isinstance(values, (list, tuple, np.ndarray))
                    or (isinstance(values, np.ndarray) and values.ndim != 1)
                    or len(values) == 0):
                raise ValueError(f"{symbolic_model}.{name} requires a value sequence.")
            coefficients[name] = values[0]
        _symbolic_gibbs_bindings(symbols, None, coefficients)
        bounds = symbolic_dict.get("temp_bounds", (0, np.inf) if melt else None)
        if bounds is None or len(bounds) != 2:
            raise ValueError(
                f"{symbolic_model} requires two explicit temperature bounds."
            )
        if melt and any(0 < bound < melt["T_melt"] for bound in bounds):
            raise ValueError(
                f"{symbolic_model} has a solid-branch boundary inside (0, T_melt); "
                "melt Gibbs export cannot preserve its exact Cp mask in XML."
            )
        symbolic_terms.append((expression, coefficients, bounds))
        for temp in bounds:
            if temp not in critical_temperatures:
                critical_temperatures.append(temp)

    # A user-supplied 10000 K endpoint already closes the last interval.
    # Adding another endpoint can leave an empty Piecewise branch when one is
    # stored as an integer and the other as a float.
    if melt:
        T_melt = melt["T_melt"]
        critical_temperatures = [temp for temp in critical_temperatures if 0 <= temp < T_melt]
        critical_temperatures.append(T_melt)
    elif 10000.0 not in critical_temperatures:
        critical_temperatures.append(10000.0)

    critical_temperatures.sort()

    res = []
    for i in range(1, len(critical_temperatures)):
        # Don't need to include  Xiong parameters because pycalphad includes the Xiong model in its calculations
        this_res = 0
        lower = critical_temperatures[i - 1]
        positive_weighted_branch = weighted_einstein is not None and 0 <= lower < 10000.
        if positive_weighted_branch:
            this_res += weighted_einstein
            if crossover is not None:
                this_res += crossover
        if "bcm" in list(model_dict.keys()):
            bcm_kwargs["T_arr"] = critical_temperatures[i] - 1.0
            bcm_expr = _bent_cable_gibbs(**bcm_kwargs)
            this_res = this_res + bcm_expr
        if "linear" in list(model_dict.keys()):
            linear_kwargs["T_arr"] = critical_temperatures[i] - 1.0
            linear_expr = _linear_gibbs(**linear_kwargs)
            this_res = this_res + linear_expr
        if "offset" in list(model_dict.keys()):
            offset_kwargs["T_arr"] = critical_temperatures[i] - 1.0
            offset_expr = _offset_gibbs(**offset_kwargs)
            this_res = this_res + offset_expr

        for expression, coefficients, bounds in symbolic_terms:
            symbolic_expr = _symbolic_gibbs(
                critical_temperatures[i] if melt else critical_temperatures[i] - 1.0,
                Cp_expression=expression,
                coefficients=coefficients,
                temp_bounds=bounds,
                ret_expr=True,
            )
            this_res = this_res + symbolic_expr
        # The same spectrum persists through melting. Keep it out of the
        # affine matching calculation, just like the native Einstein term.
        branch = this_res
        if quadrature is not None and 0 <= lower < 10000:
            branch += quadrature
        if branch != 0:
            res.append((
                branch,
                se.And(
                    v.T > lower if (positive_weighted_branch or quadrature is not None) and lower == 0
                    else v.T >= lower,
                    v.T < critical_temperatures[i],
                ),
            ))
    if melt:
        # Match the integrated solid branch's G and dG/dT. Native terms
        # are present on both sides and do not enter these affine constants.
        above = _melt_gibbs(T_melt, **melt["coefficients"])
        difference = se.sympify(this_res) - above
        anchor_G = difference.subs({v.T: T_melt})
        anchor_slope = difference.diff(v.T).subs({v.T: T_melt})
        if not all(math.isfinite(float(value)) for value in (anchor_G, anchor_slope)):
            raise ValueError("melt could not match finite solid enthalpy and entropy.")
        if quadrature is not None:
            above += quadrature
        res.append((
            above + (anchor_G - anchor_slope * T_melt) + anchor_slope * v.T,
            se.And(v.T >= T_melt, v.T < 10000.0),
        ))
    res.append((0, True))

    sympy_expr = se.Piecewise(*res)
    return sympy_expr
