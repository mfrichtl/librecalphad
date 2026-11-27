from libreCalphad.databases.db_utils import load_database, upsert_db_param_from_models
import importlib.resources as impresources
import numpy as np
from pycalphad import Database, Model, variables as v
import pytest
import symengine as se
from tinydb import where


def test_load_lc_steels_thermo_xml():
    dbf = load_database("LC-steels-thermo.xml")
    assert {"BCC_A2", "FCC_A1", "LIQUID"} <= set(dbf.phases)


def test_installed_graphite_has_calibrated_reference_without_native_theta():
    dbf = load_database("LC-steels-thermo.xml")
    phase = dbf.phases["GRAPHITE_A9"]
    assert tuple(phase.sublattices) == (1.,)
    assert phase.constituents == (frozenset({v.Species("C")}),)
    [record] = dbf.search(where("phase_name") == phase.name)
    assert record["parameter_type"] == "G"
    assert record["parameter_order"] == 0
    assert record["constituent_array"] == ((v.Species("C"),),)
    ser = dbf.refstates["C"]
    assert ser["phase"] == phase.name
    assert ser["mass"] == 12.011
    # Retained reference metadata, not the thermal values of the crossover fit.
    assert ser["H298"] == pytest.approx(1052.6633126530219)
    assert ser["S298"] == pytest.approx(5.721232611440682)

    graphite = Model(dbf, ["C"], phase.name)
    assert v.P not in graphite.GM.free_symbols
    carbon = v.SiteFraction(phase.name, 0, "C")
    room = {v.T: 298.15, v.P: 101325., carbon: 1.}
    near_zero = {**room, v.T: 1e-3}
    h_room = float(graphite.HM.subs(room))
    assert h_room == pytest.approx(0., abs=1e-8)
    assert float(graphite.SM.subs(room)) == pytest.approx(5.721944206573336, abs=1e-10)
    assert float(graphite.SM.subs(near_zero)) == pytest.approx(0., abs=1e-6)
    assert h_room - float(graphite.HM.subs(near_zero)) == pytest.approx(1051.9904805591832, abs=1e-8)
    assert float(graphite.heat_capacity.subs({**room, v.T: 6000.})) == pytest.approx(
        29.853364970364883, abs=1e-10
    )


def test_installed_diamond_uses_wagman_formation_enthalpy():
    dbf = load_database("LC-steels-thermo.xml")
    phase = dbf.phases["DIAMOND_A4"]
    assert tuple(phase.sublattices) == (1.,)
    assert phase.constituents == (frozenset({v.Species("C")}),)
    assert phase.model_hints == {}
    [record] = dbf.search(where("phase_name") == phase.name)
    assert record["parameter_type"] == "G"
    assert record["parameter_order"] == 0
    assert record["constituent_array"] == ((v.Species("C"),),)
    assert record["parameter"].free_symbols == {se.Symbol("GDIAC")}
    assert dbf.refstates["C"]["phase"] == "GRAPHITE_A9"

    def room_properties(phase_name):
        model = Model(dbf, ["C"], phase_name)
        assert v.P not in model.GM.free_symbols
        state = {v.T: 298.15, v.SiteFraction(phase_name, 0, "C"): 1.}
        return np.array([float(expr.subs(state)) for expr in (
            model.GM, model.HM, model.SM, model.heat_capacity,
        )])

    diamond = room_properties(phase.name)
    graphite = room_properties("GRAPHITE_A9")
    np.testing.assert_allclose((diamond-graphite)[:2], [2903.448363548712, 1896.6072],
                               rtol=0, atol=1e-8)
    assert diamond[3] == pytest.approx(6.1452554172539, abs=1e-10)


def test_upsert_db_param_from_einstein_model():
    db_file = impresources.files("libreCalphad.tests.test_database_files") / "test.tdb"
    dbf = Database(db_file)
    model_dict = {"einstein": {"theta": [300, "fix"]}}
    species_dict = {sp.name: sp for sp in dbf.species}
    constituent_array = ((species_dict["FE"],), (species_dict["VA"],))
    query = (
        (where("phase_name") == "BCC_A2")
        & (where("parameter_type") == "THETA")
        & (where("constituent_array") == constituent_array)
    )
    dbf = upsert_db_param_from_models(dbf, model_dict, "BCC_A2", constituent_array)
    search = dbf.search(query)
    assert len(search) == 1
    assert np.isclose(300, np.exp(float(search[0]["parameter"].args[0])))


def test_upsert_debye_model_rejected_before_database_changes():
    dbf = Database()
    models = {
        "xiong": {"beta": [2, "fix"], "p": [0.37, "fix"], "Tc": [1000, "fix"]},
        "debye": {"theta": [300, "fix"]},
    }

    with pytest.raises(NotImplementedError, match="Debye database export"):
        upsert_db_param_from_models(dbf, models, "BCC_A2", (("FE",), ("VA",)))

    assert dbf._parameters.all() == []


def test_upsert_db_param_from_xiong_model():
    db_file = impresources.files("libreCalphad.tests.test_database_files") / "test.tdb"
    dbf = Database(db_file)
    model_dict = {
        "xiong": {"beta": [5, "fix"], "p": [0.27, "fix"], "Tc": [1000, "fix"]}
    }
    species_dict = {sp.name: sp for sp in dbf.species}
    constituent_array = ((species_dict["FE"],), (species_dict["VA"],))
    dbf = upsert_db_param_from_models(dbf, model_dict, "BCC_A2", constituent_array)
    query = (
        (where("phase_name") == "BCC_A2")
        & (where("parameter_type") == "BMAGN")
        & (where("constituent_array") == constituent_array)
    )
    search = dbf.search(query)
    assert np.isclose(5, float(search[0]["parameter"].args[0]))

    query = (
        (where("phase_name") == "BCC_A2")
        & (where("parameter_type") == "TC")
        & (where("constituent_array") == constituent_array)
    )
    search = dbf.search(query)
    assert len(search) == 1
    assert np.isclose(1000, float(search[0]["parameter"].args[0]))


def test_upsert_db_param_from_twostate_model():
    db_file = impresources.files("libreCalphad.tests.test_database_files") / "test.tdb"
    dbf = Database(db_file)
    model_dict = {
        "two-state": {
            "expression": "a + b*T",
            "a": [10000, "fix"],
            "b": [5, "fix"],
            "symbols": ["a", "b"],
        }
    }
    species_dict = {sp.name: sp for sp in dbf.species}
    constituent_array = ((species_dict["FE"],), (species_dict["VA"],))
    dbf = upsert_db_param_from_models(dbf, model_dict, "BCC_A2", constituent_array)
    query = (
        (where("phase_name") == "BCC_A2")
        & (where("parameter_type") == "GD")
        & (where("constituent_array") == constituent_array)
    )
    search = dbf.search(query)
    T = se.symbols("T")
    assert search[0]["parameter"].args[0] == 10000 + 5 * T
