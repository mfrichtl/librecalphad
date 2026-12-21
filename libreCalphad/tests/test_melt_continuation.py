from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import symengine as se
from pycalphad import Database, Model, variables as v

from libreCalphad.fitting import fit_heat_capacity_candidate, prepare_fixed_energy_models
from libreCalphad.models import energy, heat_capacity
from libreCalphad.plotting import plot_heat_capacity_from_models


TM, TH, CP_HIGH = 1000., 2400., 46.
THETA, TC, BETA, P = 420., 135., 1.75, 0.28
SLOPE, QUARTIC = 0.006, 2e-12
H0, S0 = 126., 3.1
R = float(v.R)
T = v.T
GAP = 9000 - 2*T - 0.3*T*se.log(T)


def recipe(mode="fix"):
    return {
        "melt": {"T_melt": [TM, "fix"], "T_high": [TH, "fix"], "liquid_Cp": [CP_HIGH, "fix"]},
        "einstein": {"theta": [THETA, "fix"]},
        "symbolic_excess": {
            "expression": "a*T + b*T**4", "temp_bounds": [0., TM + 2.],
            "a": [0.004 if mode == "fit" else SLOPE, mode], "b": [QUARTIC, "fix"],
        },
        "symbolic_above_join": {"expression": "5", "temp_bounds": [TM, TM + 100.]},
        "two-state": {"expression": GAP},
        "xiong": {"beta": [BETA, "fix"], "p": [P, "fix"], "Tc": [TC, "fix"]},
        "offset": {"HM": [H0, "fix"], "SM": [S0, "fix"]},
    }


def properties(gibbs):
    entropy = -gibbs.diff(T)
    capacity = T * entropy.diff(T)
    return gibbs, gibbs + T * entropy, entropy, capacity, capacity.diff(T)


def reference(temperatures, a, quadrature=False):
    """Independent Gibbs formulas and matrix solve; this grid is above TC."""
    tau = T / TC
    D = 0.33471979 + 0.49649686 * (1/P - 1)
    lattice = R * (1.5*THETA + 3*T*se.log(1 - se.exp(-THETA/T)))
    if quadrature:
        # Independent two-node rule from the first four moments of 3x².
        low, high = np.roots([1., -4/3, 2/5])
        w = (0.75-high)/(low-high)
        lattice = 3*R*T*(w*se.log(1-se.exp(-THETA*low/T))
                         + (1-w)*se.log(1-se.exp(-THETA*high/T)))
    persistent = (
        lattice
        - R*T*se.log(1 + se.exp(-GAP/(R*T)))
        - R*T*se.log(1 + BETA)/D * (
            tau**-7/21 + tau**-21/630 + tau**-35/2975 + tau**-49/8232
        )
    )
    persistent_high = float(properties(persistent)[3].subs({T: TH}))
    x = (TM / TH)**6
    A, B, C = np.linalg.solve(
        [[1, 1, 1], [0, -6/TM, -12/TM], [1, x, x*x]],
        [a*TM + QUARTIC*TM**4, a + 4*QUARTIC*TM**3, CP_HIGH - persistent_high],
    )
    lower = H0 - S0*T - a*T**2/2 - QUARTIC*T**5/20
    bare_upper = A*T*(1 - se.log(T)) - (B*TM**6/30)*T**-5 - (C*TM**12/132)*T**-11
    _, h_solid, s_solid, _, _ = properties(lower - bare_upper)
    upper = bare_upper + h_solid.subs({T: TM}) - T * s_solid.subs({T: TM})
    solid = properties(persistent + lower)
    continuation = properties(persistent + upper)
    np.testing.assert_allclose(
        [float(prop.subs({T: TM})) for prop in solid],
        [float(prop.subs({T: TM})) for prop in continuation],
        atol=1e-9,
    )
    return np.array([
        [float(prop.subs({T: t})) for prop in (solid if t <= TM else continuation)]
        for t in temperatures
    ]), [A, B, C]


def solid_data():
    temperatures = [900., 155., TM, 250., TM + 0.1]
    expected, _ = reference(temperatures, SLOPE)
    observations = expected[:, 3].copy()
    observations[-1] = 900.  # An above-join observation must not enter the fit.
    return pd.DataFrame({"temperature": temperatures, "Cp": observations, "reference": "fixture"})


@pytest.mark.parametrize("backend", ["least-squares", "nelder-mead"])
def test_melt_is_derived_from_the_fitted_solid_only(backend):
    models = recipe("fit")
    data = solid_data()
    result = fit_heat_capacity_candidate(
        data, models, normalization_basis="mol atoms", optimizer_backend=backend,
        parameter_scales={"symbolic_excess": {"a": SLOPE}},
    )
    raw, fitted = heat_capacity.fit_heat_capacity(
        data, models, optimizer_backend=backend,
        parameter_scales={"symbolic_excess": {"a": SLOPE}},
    )
    assert result.outcome == "converged"
    assert raw.x.shape == (1,)
    assert models == recipe("fit")
    evidence = result.provenance["evaluation"]
    assert evidence["temperature"] == (155., 250., 900., TM)
    assert evidence["reference"] == ("fixture",) * 4
    assert evidence["synthetic"] == (False,) * 4
    np.testing.assert_allclose(result.predictions, evidence["observed_Cp"], rtol=2e-5)

    temperatures = np.array([250., TM - 1e-4, TM, TM + 1e-4, 1400., TH, 7000.])
    fixed = prepare_fixed_energy_models(result, models, reset_offsets=False)["models"]
    a = fitted["symbolic_excess"]["a"][0]
    expected, coefficients = reference(temperatures, a)
    for name, value in zip(("A", "B", "C"), coefficients, strict=True):
        assert fitted["melt"][name][0] == pytest.approx(value, rel=1e-10)
        assert fixed["melt"][name] == fitted["melt"][name]
    assert all(abs(error) < 1e-10 for error in result.provenance[
        "melt_continuation"
    ]["constraint_residuals"].values())
    np.testing.assert_allclose(
        heat_capacity.evaluate_fixed_heat_capacity(temperatures, fixed), expected[:, 3],
        rtol=1e-10,
    )


@pytest.mark.parametrize("quadrature", [False, True])
def test_melt_plot_and_native_xml_match_independent_thermodynamics(tmp_path, quadrature):
    models = recipe()
    if quadrature:
        models["debye_quadrature"] = {**models.pop("einstein"), "order": 2}
    candidate = fit_heat_capacity_candidate(
        solid_data(), models, normalization_basis="mol atoms",
    )
    fixed = prepare_fixed_energy_models(candidate, models, reset_offsets=False)["models"]
    assert candidate.outcome == "not_optimized"
    temperatures = np.array([155., TM - 0.001, TM, TM + 0.001, 1500., TH, 9000.])
    expected, _ = reference(temperatures, SLOPE, quadrature)
    G = energy.create_espei_custom_refstate_stable(fixed)
    db = Database()
    db.elements.add("FE")
    db.species.add(v.Species("FE"))
    phase = "FCC_A1"
    db.add_phase(phase, {
        "ihj_magnetic_afm_factor": 0,
        "ihj_magnetic_structure_factor": P,
    }, [1.])
    db.add_phase_constituents(phase, [["FE"]])
    db.add_structure_entry(phase, phase)
    db.refstates["FE"] = {"phase": phase, "mass": 55.845, "H298": 0., "S298": 0.}
    parameters = {"G": G, "GD": GAP, "TC": TC, "BMAGN": BETA}
    if not quadrature:
        parameters["THETA"] = np.log(THETA)
    for parameter, expression in parameters.items():
        db.add_parameter(parameter, phase, [["FE"]], 0, expression)
    path = tmp_path / "melt.xml"
    db.to_file(path, fmt="xml")
    for database in (db, Database(path)):
        model = Model(database, ["FE"], phase)
        expressions = (model.GM, model.HM, model.SM, model.CPM, model.CPM.diff(T))
        calculated = [
            [float(expr.subs({T: t, v.Y(phase, 0, "FE"): 1.})) for expr in expressions]
            for t in temperatures
        ]
        np.testing.assert_allclose(calculated, expected, rtol=1e-10, atol=2e-9)

    dataset = [{"conditions": {"T": [155., 900.]}, "values": [20., 31.], "reference": "fixture"}]
    fig, ax = plot_heat_capacity_from_models(fixed, dataset)
    try:
        combined_left, combined = [line for line in ax.lines if len(line.get_xdata())][-2:]
        assert max(combined_left.get_xdata()) <= TC < min(combined.get_xdata())
        plot_t, plot_cp = combined.get_xdata(), combined.get_ydata()
        assert TM in plot_t and TH in plot_t
        relevant = (plot_t > TC) & ((np.abs(plot_t - TM) < 20) | (plot_t > TH - 20))
        plotted, _ = reference(plot_t[relevant], SLOPE, quadrature)
        np.testing.assert_allclose(plot_cp[relevant], plotted[:, 3], rtol=1e-10)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(("changes", "message"), [
    ({"T_melt": [TM, "fit"]}, "melt.T_melt requires"),
    ({"T_high": [TM, "fix"]}, "T_melt < T_high"),
    ({"T_high": [np.inf, "fix"]}, "melt.T_high requires"),
    ({"T_high": None}, "melt.T_high requires"),
    ({"liquid_Cp": [CP_HIGH, "fit"]}, "melt.liquid_Cp requires"),
    ({"liquid_Cp": [np.nan, "fix"]}, "melt.liquid_Cp requires"),
    ({"a": [10., "fix"]}, "Legacy a/b/c"),
    ({"A": [10., "fit"]}, "A/B/C are derived"),
])
def test_melt_rejects_invalid_or_obsolete_inputs(changes, message):
    models = recipe()
    models["melt"].update(changes)
    with pytest.raises(ValueError, match=message):
        heat_capacity.fit_heat_capacity(solid_data(), models)


def test_melt_rejects_stale_derived_values_and_unsupported_combinations():
    models = recipe()
    _, fitted = heat_capacity.fit_heat_capacity(solid_data(), models)
    stale = deepcopy(fitted)
    stale["symbolic_excess"]["a"][0] *= 2
    with pytest.raises(ValueError, match="must match"):
        energy.create_espei_custom_refstate_stable(stale)
    for unsupported in ("bcm", "linear", "debye", "holzapfel"):
        with pytest.raises(ValueError, match="unsupported"):
            heat_capacity.fit_heat_capacity(solid_data(), {**models, unsupported: {}})
    models["xiong"]["Tc"][0] = TM
    with pytest.raises(ValueError, match="transition cannot coincide"):
        energy.create_espei_custom_refstate_stable(models)


def test_melt_limits_of_xml_export_and_native_only_anchor():
    models = recipe()
    models["melt"]["T_high"][0] = 10000.
    _, fitted = heat_capacity.fit_heat_capacity(solid_data(), models)
    with pytest.raises(ValueError, match="below the 10000 K native window"):
        energy.create_espei_custom_refstate_stable(fitted)

    models = recipe()
    models["symbolic_excess"]["temp_bounds"][0] = 298.15
    _, fitted = heat_capacity.fit_heat_capacity(solid_data(), models)
    with pytest.raises(ValueError, match="solid-branch boundary"):
        energy.create_espei_custom_refstate_stable(fitted)

    models = recipe()
    models["melt"]["native_GD_Cp_at_T_high"] = [1., "fix"]
    with pytest.raises(ValueError, match="requires frozen A/B/C and no two-state"):
        energy.create_espei_custom_refstate_stable(models)
