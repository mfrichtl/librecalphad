"""Finite Debye spectrum: independent moments, numerical integral and export."""

import numpy as np
import pandas as pd
import pytest
from pycalphad import Database, calculate, variables as v

from libreCalphad.fitting import fit_heat_capacity_candidate, prepare_fixed_energy_models
from libreCalphad.models import energy, heat_capacity as hc
from libreCalphad.models.debye_quadrature import debye_quadrature_modes


@pytest.mark.parametrize("order", [1, 3, 4, 6, 8, 64])
def test_normalized_debye_spectrum(order):
    modes = debye_quadrature_modes(420., order)
    x = np.array(modes["theta"])/420.
    weights = np.array(modes["weights"])
    assert np.all((0 < x) & (x < 1)) and np.all(weights > 0)
    for k in range(2*order):
        assert weights @ x**k == pytest.approx(3/(k+3), abs=1e-12)


@pytest.mark.parametrize("order", [0, -3, 65, 2.5, True, [6, "fit"]])
def test_order_is_fixed_integer(order):
    with pytest.raises(ValueError, match="order"):
        energy.create_espei_custom_refstate_stable({"debye_quadrature": {"theta": 400, "order": order}})


@pytest.mark.parametrize("theta", [0, -1, np.inf, np.nan, False, []])
def test_invalid_temperature(theta):
    with pytest.raises(ValueError, match="theta"):
        energy.create_espei_custom_refstate_stable({"debye_quadrature": {"theta": theta, "order": 4}})


@pytest.mark.parametrize("backend", ["least-squares", "nelder-mead"])
def test_fit_one_temperature_and_freeze_order(backend):
    t = np.array([60., 100., 150., 220., 300., 600.])
    data = pd.DataFrame({"temperature": t, "Cp": hc._debye_Cp(t, 430.), "reference": "integral"})
    models = {"debye_quadrature": {"theta": [350., [150., 550.], "fit"], "order": 8}}
    candidate = fit_heat_capacity_candidate(
        data, models, normalization_basis="mol atoms", optimizer_backend=backend,
        parameter_scales={"debye_quadrature": {"theta": 400.}},
    )
    # Nelder–Mead stops in scaled coordinates (1e-4 corresponds to 0.04 K).
    assert candidate.coefficients["debye_quadrature"] == {"theta": pytest.approx(430., abs=.04)}
    fixed = prepare_fixed_energy_models(candidate, models, reset_offsets=True)["models"]
    assert fixed["debye_quadrature"]["order"] == 8
    np.testing.assert_allclose(hc.evaluate_fixed_heat_capacity(t, fixed), data.Cp, rtol=3e-4)
    assert hc.evaluate_fixed_heat_capacity([0.], fixed)[0] == 0
    with pytest.raises(ValueError, match="multiple lattice"):
        energy.create_espei_custom_refstate_stable({**fixed, "einstein": {"theta": [300.]}})


def test_compiled_thermal_gibbs_before_after_xml(tmp_path):
    db = Database()
    db.elements.add("FE")
    db.species.add(v.Species("FE"))
    db.add_phase("BCC_A2", {}, [1.])
    db.add_phase_constituents("BCC_A2", [["FE"]])
    db.add_structure_entry("BCC_A2", "BCC_A2")
    db.refstates["FE"] = {"phase": "BCC_A2", "mass": 55.845, "H298": 0., "S298": 0.}
    g = energy.create_espei_custom_refstate_stable({"debye_quadrature": {"theta": 430., "order": 8}})
    db.add_parameter("G", "BCC_A2", [["FE"]], 0, g)
    path = tmp_path/"lattice.xml"
    db.to_file(path)
    t = np.array([1., 10., 60., 100., 298.15, 920., 2000.])
    zpe = 9*float(v.R)*430/8
    integral = {"GM": energy._debye_gibbs(t, 430.)-zpe,
                "HM": energy._debye_enthalpy(t, 430.)-zpe,
                "SM": energy._debye_entropy(t, 430.), "CPM": hc._debye_Cp(t, 430.)}
    modes = debye_quadrature_modes(430., 8)
    u = np.array(modes["theta"])/t[:, None]
    w = np.array(modes["weights"])
    g = 3*float(v.R)*t*(np.log1p(-np.exp(-u)) @ w)
    h = 3*float(v.R)*t*((u/np.expm1(u)) @ w)
    expected = {"GM": g, "HM": h, "SM": (h-g)/t, "CPM": hc._debye_quadrature_Cp(t, 430., 8)}
    for database in (db, Database(path)):
        for prop, values in integral.items():
            result = calculate(database, ["FE"], "BCC_A2", T=t, P=101325, output=prop)
            actual = result[prop].values.ravel()
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected[prop], rtol=1e-10, atol=1e-9)
            # Finite nodes do not integrate log(x) exactly, nor give a T³ tail.
            np.testing.assert_allclose(actual[2:], values[2:], rtol=1e-3, atol=1e-6)
