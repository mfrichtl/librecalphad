import json
import warnings
from copy import deepcopy

from importlib import resources as impresources
from libreCalphad import plotting as lcplt
from libreCalphad.models import heat_capacity as hc
import matplotlib as mp
import numpy as np
from pycalphad import Database, variables as v
import pytest
from tinydb import TinyDB, where
from tinydb.storages import MemoryStorage


def load_datasets(paths):
    """Load the explicit ESPEI-format fixture rows without discovering plugins."""
    datasets = TinyDB(storage=MemoryStorage)
    datasets.insert_multiple(json.loads(path.read_text()) for path in paths)
    return datasets


@pytest.mark.parametrize(
    "lattice_model,lattice_function",
    [("holzapfel", hc._holzapfel_debye_Cp), ("debye", hc._debye_Cp)],
)
def test_plot_melt_combined_curve_replaces_solid_regardless_of_model_order(
    lattice_model, lattice_function
):
    models = {
        "melt": {
            "T_melt": [1000, "fix"],
            "a": [46 - 3 * hc.R, "fix"],
            "b": [0, "fix"],
            "c": [0, "fix"],
        },
        lattice_model: {"theta": [300, "fix"]},
    }
    dataset = [
        {
            "conditions": {"T": [500, 1500]},
            "values": [25, 46],
            "reference": "test",
        }
    ]
    fig, ax = lcplt.plot_heat_capacity_from_models(models, dataset)
    combined = [line for line in ax.lines if len(line.get_xdata()) == 1000][-1]
    temps = np.asarray(combined.get_xdata())
    capacities = np.asarray(combined.get_ydata())
    assert np.allclose(
        capacities[temps > 1000],
        lattice_function(temps[temps > 1000], 300) + 46 - 3 * hc.R,
    )
    assert np.allclose(
        capacities[temps <= 1000],
        lattice_function(temps[temps <= 1000], 300),
    )
    mp.pyplot.close(fig)


def test_plot_fitted_debye_heat_capacity():
    temperatures = [50.0, 300.0, 1500.0]
    capacities = hc.R * np.array(
        [0.796790667335548624, 2.855196407109838342, 2.994008560858668753]
    )
    dataset = [
        {
            "output": "CPM",
            "conditions": {"T": temperatures},
            "values": capacities.tolist(),
            "reference": "synthetic Debye",
        }
    ]
    _, models = hc.fit_heat_capacity(dataset, {"debye": {"theta": [250, "fit"]}})

    fig, ax = lcplt.plot_heat_capacity_from_models(models, dataset)
    try:
        curves = [line for line in ax.lines if len(line.get_xdata()) == 1000]
        assert len(curves) == 2
        for line in curves:
            temperatures = np.asarray(line.get_xdata())
            expected = hc._debye_Cp(temperatures, theta=models["debye"]["theta"][0])
            np.testing.assert_allclose(line.get_ydata(), expected)
    finally:
        mp.pyplot.close(fig)


@pytest.mark.parametrize("fit_first", [False, True])
@pytest.mark.parametrize("cache", [None, [-999., 42.]])
def test_plot_heat_capacity_from_symbolic(fit_first, cache):
    model_dict = {
        "symbolic": {
            "expression": "c + slope*T",
            "symbols": ["WRONG"],
            "c": [7., "fix"],
            "slope": [0.02, [0., 0.1], "fit"] if fit_first else [0.03, "fix"],
        }
    }
    datasets = [{"output": "CPM", "conditions": {"T": [300., 600., 900.]},
                 "values": [16., 25., 34.], "reference": "synthetic"}]
    if fit_first:
        _, model_dict = hc.fit_heat_capacity(datasets, model_dict)
        assert model_dict["symbolic"]["slope"][0] == pytest.approx(0.03, abs=1e-5)
    if cache is not None:
        model_dict["symbolic"]["variable_values"] = cache
    else:
        model_dict["symbolic"].pop("variable_values", None)
    before = deepcopy(model_dict)
    fig, ax = lcplt.plot_heat_capacity_from_models(model_dict, datasets)
    try:
        assert isinstance(fig, mp.figure.Figure)
        assert isinstance(ax, mp.axes._axes.Axes)
        curves = [line for line in ax.lines if len(line.get_xdata()) == 1000]
        assert len(curves) == 2
        for curve in curves:
            temperature = np.asarray(curve.get_xdata())
            expected = np.where(
                temperature > 0,
                7. + model_dict["symbolic"]["slope"][0] * temperature, 0.,
            )
            np.testing.assert_allclose(curve.get_ydata(), expected, rtol=1e-14, atol=0.)
        assert model_dict == before
    finally:
        mp.pyplot.close(fig)


def test_plot_calculate_heat_capacity():
    db_file = (
        impresources.files("libreCalphad.tests.test_database_files")
        / "LC-steels-input.xml"
    )
    dbf = Database(db_file)
    components = ["FE", "VA"]
    phases = ["BCC_A2"]
    conditions = {v.N: 1, v.T: (0, 2000, 10), v.P: 101325}
    fig, ax = lcplt.plot_calculated_heat_capacity(dbf, components, phases, conditions)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Isobaric Heat Capacity (J/K/mol-formula)")
    assert isinstance(fig, mp.figure.Figure)
    assert isinstance(ax, mp.axes._axes.Axes)


def test_plot_calculate_heat_capacity_with_dataset_query():
    dataset_file = (
        impresources.files("libreCalphad.tests.test_datasets")
        / "FE-CPM-BCC_A2-Kollie1969.json"
    )
    datasets = load_datasets([dataset_file])
    query = (
        (where("phases") == ["BCC_A2"])
        & (where("components") == ["FE", "VA"])
        & (where("output") == "CPM")
    )
    search_results = datasets.search(query)
    db_file = (
        impresources.files("libreCalphad.tests.test_database_files")
        / "LC-steels-input.xml"
    )
    dbf = Database(db_file)
    components = ["FE", "VA"]
    phases = ["BCC_A2"]
    conditions = {v.N: 1, v.T: (0, 2000, 10), v.P: 101325}
    fig, ax = lcplt.plot_calculated_heat_capacity(
        dbf, components, phases, conditions, datasets=search_results
    )
    assert isinstance(fig, mp.figure.Figure)
    assert isinstance(ax, mp.axes._axes.Axes)


def test_plot_calculate_heat_capacity_with_datasets():
    dataset_file = (
        impresources.files("libreCalphad.tests.test_datasets")
        / "FE-CPM-BCC_A2-Kollie1969.json"
    )
    datasets = load_datasets([dataset_file])
    db_file = (
        impresources.files("libreCalphad.tests.test_database_files")
        / "LC-steels-input.xml"
    )
    dbf = Database(db_file)
    components = ["FE", "VA"]
    phases = ["BCC_A2"]
    conditions = {v.N: 1, v.T: (0, 2000, 10), v.P: 101325}
    fig, ax = lcplt.plot_calculated_heat_capacity(
        dbf, components, phases, conditions, datasets=datasets
    )
    assert isinstance(fig, mp.figure.Figure)
    assert isinstance(ax, mp.axes._axes.Axes)


def test_plot_calculate_gibbs_energies():
    db_file = (
        impresources.files("libreCalphad.tests.test_database_files")
        / "LC-steels-input.xml"
    )
    dbf = Database(db_file)
    components = ["FE", "VA"]
    phases = ["BCC_A2"]
    conditions = {v.N: 1, v.T: (0, 2000, 10), v.P: 101325}
    fig, ax = lcplt.plot_calculated_gibbs_energies(dbf, components, phases, conditions)
    assert isinstance(fig, mp.figure.Figure)
    assert isinstance(ax, mp.axes._axes.Axes)


def test_plot_calculate_gibbs_energies_with_datasets():
    dataset_file = (
        impresources.files("libreCalphad.tests.test_datasets")
        / "FE-CPM-BCC_A2-Kollie1969.json"
    )
    datasets = load_datasets([dataset_file])
    query = (
        (where("phases") == ["BCC_A2"])
        & (where("components") == ["FE", "VA"])
        & (where("output") == "CPM")
    )
    search_results = datasets.search(query)
    db_file = (
        impresources.files("libreCalphad.tests.test_database_files")
        / "LC-steels-input.xml"
    )
    dbf = Database(db_file)
    components = ["FE", "VA"]
    phases = ["BCC_A2"]
    conditions = {v.N: 1, v.T: (0, 2000, 10), v.P: 101325}
    fig, ax = lcplt.plot_calculated_gibbs_energies(
        dbf, components, phases, conditions, datasets=search_results
    )
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Isobaric Heat Capacity (J/K/mol-formula)")
    assert isinstance(fig, mp.figure.Figure)
    assert isinstance(ax, mp.axes._axes.Axes)


def test_plot_calculate_gibbs_energies_with_transition_temperature_printing():
    db_file = (
        impresources.files("libreCalphad.tests.test_database_files")
        / "LC-steels-input.xml"
    )
    dbf = Database(db_file)
    components = ["FE", "VA"]
    phases = ["BCC_A2"]
    conditions = {v.N: 1, v.T: (0, 2000, 10), v.P: 101325}
    fig, ax = lcplt.plot_calculated_gibbs_energies(
        dbf, components, phases, conditions, print_transition_temps=True
    )
    assert isinstance(fig, mp.figure.Figure)
    assert isinstance(ax, mp.axes._axes.Axes)


def test_plot_delta_energies():
    db_file = (
        impresources.files("libreCalphad.tests.test_database_files")
        / "LC-steels-input.xml"
    )
    dbf = Database(db_file)
    dataset_folder = impresources.files("libreCalphad.tests.test_datasets")
    datasets = load_datasets(sorted(dataset_folder.glob("*.json")))
    components = ["FE", "VA"]
    phases = ["BCC_A2", "FCC_A1"]
    conditions = {v.N: 1, v.T: (0, 2000, 10), v.P: 101325}
    fig, ax = lcplt.plot_delta_energies(
        dbf, components, phases, conditions, datasets, output="GM"
    )
    assert isinstance(fig, mp.figure.Figure)
    assert isinstance(ax, mp.axes._axes.Axes)


def test_plot_delta_energies_with_error():
    db_file = (
        impresources.files("libreCalphad.tests.test_database_files")
        / "LC-steels-input.xml"
    )
    dbf = Database(db_file)
    dataset_folder = impresources.files("libreCalphad.tests.test_datasets")
    datasets = load_datasets(sorted(dataset_folder.glob("*.json")))
    components = ["FE", "VA"]
    phases = ["BCC_A2", "FCC_A1"]
    conditions = {v.N: 1, v.T: (0, 2000, 10), v.P: 101325}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, ax = lcplt.plot_delta_energies(
            dbf, components, phases, conditions, datasets, output="GM", error=True
        )
    assert isinstance(fig, mp.figure.Figure)
    assert isinstance(ax, mp.axes._axes.Axes)
