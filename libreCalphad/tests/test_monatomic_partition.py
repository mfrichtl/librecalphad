"""Independent population-moment checks for the monatomic Gibbs export."""

import numpy as np
from pycalphad import Database, Model, variables as v
import pytest
import symengine as se

from libreCalphad.models.energy import create_espei_custom_refstate_stable


BLOCK = {"theta_K": [0., 37.12345678912345, 13000.], "degeneracy": [2, 3, 7],
         "T_ref_K": 298.15}


@pytest.mark.parametrize("dh,ds", [(0., 0.), (510300.987654321, 141.123456789)])
def test_monatomic_partition_properties_after_xml(tmp_path, dh, ds):
    terms = {"monatomic_partition": BLOCK}
    if dh or ds:
        terms["offset"] = {"HM": [dh], "SM": [ds]}
    database = Database()
    database.elements.add("C")
    database.species.add(v.Species("C"))
    database.refstates["C"] = {"phase": "GRAPHITE_A9", "mass": 12.011, "H298": 0., "S298": 0.}
    database.add_phase("GAS", {}, [1.])
    database.add_phase_constituents("GAS", [["C"]])
    database.add_structure_entry("GAS", "GAS")
    database.symbols["GGASC"] = create_espei_custom_refstate_stable(terms)
    database.add_parameter("G", "GAS", [["C"]], 0, se.Symbol("GGASC"))
    path = tmp_path / "monatomic.xml"
    database.to_file(path)
    t = np.array([0.01, 10., 40., 298.15, 4000., 6000., 9999.999])
    theta, g = (np.asarray(BLOCK[name])[:, None] for name in ("theta_K", "degeneracy"))
    weights = g * np.exp(-theta/t)
    z = weights.sum(axis=0)
    mean = (weights*theta).sum(axis=0)/z
    variance = (weights*(theta-mean)**2).sum(axis=0)/z
    r = float(v.R)
    h = 2.5*r*t + r*mean + dh
    s = 2.5*r*np.log(t/BLOCK["T_ref_K"]) + r*(np.log(z)+mean/t) + ds
    cp = 2.5*r + r*variance/t**2
    for db in (database, Database(path)):
        model = Model(db, ["C"], "GAS")
        y, = model.site_fractions
        actual = [[float(expr.subs({v.T: temp, y: 1.})) for temp in t]
                  for expr in (model.GM, model.HM, model.SM, model.CPM)]
        np.testing.assert_allclose(actual, [h-t*s, h, s, cp], rtol=1e-12, atol=2e-8)
        assert all(v.P not in expr.free_symbols for expr in (model.GM, model.HM, model.SM, model.CPM))


@pytest.mark.parametrize("changes,match", [
    ({"theta_K": [0]}, "aligned"),
    ({"theta_K": [1, 37, 13000]}, "ordered from zero"),
    ({"theta_K": [0, 37, 37]}, "ordered from zero"),
    ({"theta_K": [0, 37, float("inf")]}, "ordered from zero"),
    ({"degeneracy": [1, True, 5]}, "positive integers"),
    ({"degeneracy": [1, 1.5, 5]}, "positive integers"),
    ({"T_ref_K": 0}, "positive and finite"),
    ({"pressure": 101325}, "requires theta_K"),
])
def test_monatomic_partition_rejects_invalid_level_input(changes, match):
    with pytest.raises(ValueError, match=match):
        create_espei_custom_refstate_stable({"monatomic_partition": {**BLOCK, **changes}})


@pytest.mark.parametrize("extras,match", [
    ({"two-state": {}}, "only an optional affine offset"),
    ({"offset": {"enthalpy": [1]}}, "named HM and SM"),
    ({"offset": {"SM": [float("nan")]}}, "finite value sequences"),
    ({"offset": {"HM": 1}}, "finite value sequences"),
])
def test_monatomic_partition_rejects_other_contributions(extras, match):
    with pytest.raises(ValueError, match=match):
        create_espei_custom_refstate_stable({"monatomic_partition": BLOCK, **extras})
