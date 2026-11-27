"""Analytic acoustic–Einstein LCRefState export."""

import numpy as np
import pytest
from pycalphad import Database, Model, variables as v
from scipy.integrate import quad
import symengine as se

from libreCalphad.databases.endmember_implementation import verify_implementation_roundtrip
from libreCalphad.models.energy import create_espei_custom_refstate_stable


COEFFICIENTS = {"a": .3827139571557653, "b": .7654321987654321, "c": 1.432198765432198,
                "k": .04, "v": .15, "w": .4}


@pytest.mark.parametrize("offset", [{}, {"HM": [1500.], "SM": [.07]}])
def test_acoustic_einstein_export_matches_quadrature_and_xml(tmp_path, offset):
    a, b, c, k, weight, w = COEFFICIENTS.values()

    def cp(t):
        x = t / 1000

        def oscillator(z):
            return z**2 * np.exp(-z) / np.expm1(-z)**2

        return 24.943416 * (
            w * (x*x/(x*x+a*a))**1.5
            + (1-w) * (weight*oscillator(b/x) + (1-weight)*oscillator(c/x))
            + k*x**4/(1+x**3)
        )

    seed = Database()
    seed.elements.add("C")
    seed.species.add(v.Species("C"))
    seed.add_phase("DIAMOND_A4", {}, [1.])
    seed.add_phase_constituents("DIAMOND_A4", [["C"]])
    seed.add_structure_entry("DIAMOND_A4", "DIAMOND_A4")
    seed.refstates["C"] = {"mass": 12.011, "phase": "DIAMOND_A4", "H298": 0., "S298": 0.}
    path = tmp_path / "diamond.xml"
    seed.to_file(path)
    seed = Database(path)
    seed.symbols["GDIAC"] = create_espei_custom_refstate_stable({
        "acoustic_einstein": COEFFICIENTS, "offset": offset,
    })
    seed.add_parameter("G", "DIAMOND_A4", [["C"]], 0, se.Symbol("GDIAC"))
    seed.to_file(path, if_exists="overwrite")
    saved = Database(path)
    assert verify_implementation_roundtrip(seed, saved)["status"] == "passed"
    for db in (seed, saved):
        model = Model(db, ["C"], "DIAMOND_A4")
        for t in (1., 10., 298.15, 1100., 9999.99, 10000., 10000.01):
            h = quad(cp, 0., t, epsabs=1e-10)[0] + offset.get("HM", [0.])[0]
            s = quad(lambda u: cp(u)/u, 0., t, epsabs=1e-11)[0] + offset.get("SM", [0.])[0]
            state = {v.T: t, v.SiteFraction("DIAMOND_A4", 0, "C"): 1.}
            actual = [float(x.subs(state)) for x in (
                model.GM, model.HM, model.SM, model.heat_capacity,
            )]
            np.testing.assert_allclose(actual, [h-t*s, h, s, cp(t)], atol=1e-8, rtol=1e-11)
        for t in (-1., 10000., 10000.01):
            assert float(db.symbols["GDIAC"].subs({v.T: t})) == 0.


@pytest.mark.parametrize(("block", "message"), [
    ({}, "named scalars"),
    ({**COEFFICIENTS, "a": [1.]}, "finite scalars"),
    ({**COEFFICIENTS, "a": False}, "finite scalars"),
    ({**COEFFICIENTS, "a": 1e300}, "representable"),
    ({**COEFFICIENTS, "b": 2.}, "ordered modes"),
    ({**COEFFICIENTS, "w": 2.}, "weights"),
    ({**COEFFICIENTS, "k": -1.}, "nonnegative"),
])
def test_acoustic_einstein_rejects_invalid_coefficients(block, message):
    with pytest.raises(ValueError, match=message):
        create_espei_custom_refstate_stable({"acoustic_einstein": block})


def test_acoustic_einstein_rejects_companion_terms_and_malformed_offset():
    with pytest.raises(ValueError, match="only an optional affine offset"):
        create_espei_custom_refstate_stable({
            "acoustic_einstein": COEFFICIENTS, "einstein": {"theta": [200.0]},
        })
    with pytest.raises(ValueError, match="finite value sequences"):
        create_espei_custom_refstate_stable({
            "acoustic_einstein": COEFFICIENTS, "offset": {"HM": [np.inf]},
        })
