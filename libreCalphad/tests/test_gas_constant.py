"""Thermodynamics use the native pycalphad gas constant without rescaling."""

import numpy as np
from pycalphad import Database, Model, variables as v
import symengine as se

from libreCalphad import utilities
from libreCalphad.models import energy, heat_capacity, rk_fit, thermodynamics


def test_gas_constant_aliases_remain_numeric_and_match_pycalphad():
    for constant in (
        energy.R, heat_capacity.R, rk_fit.R_J, thermodynamics.R, utilities.R,
    ):
        assert type(constant) is float
        assert constant == float(v.R)


def test_einstein_and_two_state_match_native_properties_after_xml(tmp_path):
    theta = 608.
    gap = 34523 - 24.6*v.T + 1.93765*v.T*se.log(v.T)
    temperatures = np.array([100., 298.15, 1809., 4774., 6000.])
    db = Database()
    db.elements.add("C")
    db.species.add(v.Species("C"))
    db.add_phase("LIQUID", {}, [1.])
    db.add_phase_constituents("LIQUID", [["C"]])
    db.add_structure_entry("LIQUID", "LIQUID")
    db.refstates["C"] = {"phase": "LIQUID", "mass": 12.011, "H298": 0., "S298": 0.}
    db.add_parameter("THETA", "LIQUID", [["C"]], 0, np.log(theta))
    db.add_parameter("GD", "LIQUID", [["C"]], 0, gap)
    path = tmp_path / "native.xml"
    db.to_file(path)

    g = energy._einstein_gibbs(temperatures, theta) + energy._twostate_gibbs(temperatures, gap)
    s = energy._einstein_entropy(temperatures, theta) + energy._twostate_entropy(temperatures, gap, [])
    cp = heat_capacity._einstein_Cp(temperatures, theta) + heat_capacity._twostate_Cp(
        temperatures, expression=gap,
    )
    expected = np.column_stack([g, g + temperatures*s, s, cp])

    for database in (db, Database(path)):
        model = Model(database, ["C"], "LIQUID")
        site_fraction = v.Y("LIQUID", 0, "C")
        properties = (model.GM, model.HM, model.SM, model.CPM)
        actual = [
            [float(expr.subs({v.T: t, site_fraction: 1.})) for expr in properties]
            for t in temperatures
        ]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)
