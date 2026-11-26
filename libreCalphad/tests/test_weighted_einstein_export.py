"""Thermal-only weighted Einstein reference-state export."""

import numpy as np
from pycalphad import Database, Model, variables as v
import pytest
from scipy.integrate import quad
import symengine as se

from libreCalphad.models.energy import R, create_espei_custom_refstate_stable


def test_weighted_einstein_gibbs_matches_integrated_cp_after_xml(tmp_path):
    theta = np.array([65., 193., 448., 947., 1953.])
    weights = np.array([.01, .04, .12, .35, .48])
    a, b = 5.5e-4, 6.3e-15
    offset_h, offset_s = -1052., .02
    registry = {
        "weighted_einstein": {"theta": theta.tolist(), "weights": weights.tolist()},
        "symbolic": {"expression": "a*T + b*T**4", "a": [a], "b": [b],
                     "temp_bounds": [0., 10000.]},
        "offset": {"HM": [offset_h], "SM": [offset_s]},
    }

    def cp(t):
        x = theta / t
        return 3 * R * np.dot(weights, x*x*np.exp(-x) / np.expm1(-x)**2) + a*t + b*t**4

    db = Database()
    db.elements.add("C")
    db.species.add(v.Species("C"))
    db.add_phase("GRAPHITE_A9", {}, [1])
    db.add_phase_constituents("GRAPHITE_A9", [["C"]])
    db.symbols["GHSERCC"] = create_espei_custom_refstate_stable(registry)
    db.add_parameter("G", "GRAPHITE_A9", [["C"]], 0, se.Symbol("GHSERCC"))
    xml = tmp_path / "graphite.xml"
    db.to_file(xml)
    assert float(db.symbols["GHSERCC"].subs({v.T: 0.})) == 0.
    temperatures = [0.001, 1., 20., 298.15, 3000., 6000., 9999.999]
    expected = []
    for t in temperatures:
        h = offset_h + quad(cp, 0., t, epsabs=1e-10)[0]
        s = offset_s + quad(lambda q: cp(q)/q, 0., t, epsabs=1e-11)[0]
        expected.append([h-t*s, h, s, cp(t)])
    for stage in (db, Database(xml)):
        raw = stage.symbols["GHSERCC"]
        # The XML format reloads the lower endpoint as inclusive. Do not
        # evaluate the expression at exactly zero after serialization.
        assert all(float(raw.subs({v.T: t})) == 0. for t in (-1., 10000., 10000.01))
        model = Model(stage, ["C"], "GRAPHITE_A9")
        actual = [
            [float(expr.subs({v.T: t, v.SiteFraction("GRAPHITE_A9", 0, "C"): 1.}))
             for expr in (model.GM, model.HM, model.SM, model.heat_capacity)]
            for t in temperatures
        ]
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-8)


@pytest.mark.parametrize("block,message", [
    ({}, "requires theta and weights"),
    ({"theta": [100., 200.], "weights": [1.]}, "aligned sequences"),
    ({"theta": [], "weights": []}, "aligned sequences"),
    ({"theta": [0.], "weights": [1.]}, "positive and finite"),
    ({"theta": [np.inf], "weights": [1.]}, "positive and finite"),
    ({"theta": [100.], "weights": [True]}, "positive and finite"),
    ({"theta": [100.], "weights": [.95]}, "sum to one"),
])
def test_weighted_einstein_rejects_invalid_modes(block, message):
    with pytest.raises(ValueError, match=message):
        create_espei_custom_refstate_stable({"weighted_einstein": block})


@pytest.mark.parametrize("other", ["einstein", "xiong", "melt", "two-state", "typo"])
def test_weighted_einstein_rejects_undeclared_companion_model(other):
    with pytest.raises(ValueError, match="supports only symbolic and affine"):
        create_espei_custom_refstate_stable({
            "weighted_einstein": {"theta": [100.], "weights": [1.]}, other: {},
        })


def test_symbolic_bounds_do_not_extend_weighted_term_past_registry_window():
    symbolic = {"expression": "a*T", "a": [0.002], "temp_bounds": [0., 12000.]}
    gibbs = create_espei_custom_refstate_stable({
        "weighted_einstein": {"theta": [100.], "weights": [1.]}, "symbolic": symbolic,
    })
    for temperature in (10000., 11000.):
        assert float(gibbs.subs({v.T: temperature})) == pytest.approx(-0.001 * temperature**2)
