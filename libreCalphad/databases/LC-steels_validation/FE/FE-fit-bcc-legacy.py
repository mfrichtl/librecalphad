"""LEGACY combined assessment workflow; NOT a safe candidate-fit driver.

This archived script retains known convergence, caching, reference-convention,
and offset-calibration issues. It overwrites assessment files and companion
registries. Use FE-fit-bcc.py for new fits. Execution requires an explicit risk
acknowledgment; neither that flag nor this archive constitutes scientific approval.
"""

import argparse

if __name__ != "__main__":
    raise RuntimeError("The legacy BCC assessment script is not an importable API.")
_legacy_parser = argparse.ArgumentParser(description=__doc__)
_legacy_parser.add_argument(
    "--run-legacy-assessment", action="store_true", required=True,
    help="Acknowledge that the legacy workflow overwrites assessment inputs/outputs.",
)
_legacy_parser.parse_args()

from espei.datasets import load_datasets, recursive_glob
from importlib import reload
import importlib.resources as impresources
import json
from libreCalphad.atomic_io import write_json_atomic, write_xml_atomic
from libreCalphad.databases.db_utils import load_database, upsert_db_param_from_models
from libreCalphad.models.energy import (
    calculate_offset,
    calculate_transition_energies,
    create_espei_custom_refstate_stable,
    upsert_custom_refstate_json,
)
from libreCalphad.models.heat_capacity import fit_heat_capacity
from libreCalphad.plotting import (
    plot_calculated_gibbs_energies,
    plot_calculated_heat_capacity,
    plot_delta_energies,
    plot_heat_capacity_from_models,
)
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from pathlib import Path
from pycalphad import calculate, Database, variables as v
from scipy.optimize import minimize
import seaborn as sns
from skopt import gp_minimize
import symengine as se
from tinydb import where
import yaml

FE_DIR = Path(__file__).resolve().parent

param_gen_file = impresources.files("libreCalphad.databases") / "run_param_gen.yaml"
with open(param_gen_file, "r") as f:
    dataset_folder = yaml.safe_load(f)["system"]["datasets"]
datasets = load_datasets(recursive_glob(dataset_folder))
components = ["FE", "VA"]
phase = ["BCC_A2"]
query = (
    (where("phases") == phase)
    & (where("components") == components)
    & (where("output") == "CPM")
)
search_results = datasets.search(query)

param_input_file = FE_DIR / "FE-params.json"

with open(param_input_file, "r") as f:
    model_dict_input = json.load(f)
min_fits, model_dict = fit_heat_capacity(
    search_results, model_dict_input[phase[0]], verbose=True
)
T_melt = model_dict["melt"]["T_melt"][0]

fitted_params_file = FE_DIR / "_fitted_params.json"
if fitted_params_file.exists():
    with fitted_params_file.open("r") as f:
        params_json = json.load(f)
else:
    params_json = {"FE": {}}
params_json.setdefault("FE", {})[phase[0]] = model_dict
write_json_atomic(fitted_params_file, params_json, indent=4)

# TODO: Define acceptance criteria and an approval step before promoting a fit
# to assessment inputs/databases. For now, retain results even if not converged.
if np.isscalar(min_fits):
    fit_diagnostics = {
        "success": bool(np.isfinite(min_fits)),
        "status": 0 if np.isfinite(min_fits) else 1,
        "message": "All parameters fixed; no optimization performed.",
        "iterations": 0,
        "evaluations": 1,
        "parameters": [],
        "objective": float(min_fits),
    }
else:
    fit_diagnostics = {
        "success": bool(min_fits.success),
        "status": int(min_fits.status),
        "message": str(min_fits.message),
        "iterations": int(min_fits.nit),
        "evaluations": int(min_fits.nfev),
        "parameters": np.asarray(min_fits.x).tolist(),
        "objective": float(min_fits.fun),
    }
fit_diagnostics.update(
    {
        "objective_name": "relative_residual_norm",
        "objective_units": "dimensionless",
        "dataset_count": len(search_results),
        "references": sorted({dataset["reference"] for dataset in search_results}),
    }
)
diagnostics_file = FE_DIR / "_fit_diagnostics.json"
if diagnostics_file.exists():
    with diagnostics_file.open("r") as f:
        diagnostics_json = json.load(f)
else:
    diagnostics_json = {"FE": {}}
diagnostics_json.setdefault("FE", {})[phase[0]] = fit_diagnostics
write_json_atomic(diagnostics_file, diagnostics_json, indent=4)

fig, ax = plot_heat_capacity_from_models(model_dict, datasets, phase, components)
try:
    fig.savefig(FE_DIR / "FE-BCC-CPM_fits.png")
finally:
    plt.close(fig)


# TODO: Separate Cp fitting/persistence from reference-state updates, database
# generation, property validation, and multi-phase energy-offset fitting below.
# Need to add the lattice stability for FE also, can directly write it to the json
refstate_file = impresources.files("refstate") / "LCRefstates.json"
with open(refstate_file, "r") as f:
    refstate_dict = json.load(f)
refstate_dict["FE-BCC_A2"] = "GHSERFE"
write_json_atomic(refstate_file, refstate_dict, indent=True)

# and update the SER
ser_file = impresources.files("refstate") / "LCSERparams.json"
with open(ser_file, "r") as f:
    ser_dict = json.load(f)
# ser_dict["FE"] = {"phase": "BCC_A2", "mass": 55.847, "H298": H298, "S298": S298}
write_json_atomic(ser_file, ser_dict, indent=True)

# Update the refstate file
refstate_file = impresources.files("refstate") / "LCRefstates.json"

# Add the fitted refstate results
# Not passing the phase as a kwarg makes libreCalphad assume this is a stable phase Gibbs energy expression
upsert_custom_refstate_json(refstate_file, "FE", min_fits, model_dict=model_dict)

# load espei to load the new definition
import espei

# Now let's update the input dbf
input_db_file = impresources.files("libreCalphad.databases") / "LC-steels-input.xml"
input_dbf = Database(input_db_file)
species_dict = {sp.name: sp for sp in input_dbf.species}
constituent_array = ((species_dict["FE"],), (species_dict["VA"],))
input_dbf = upsert_db_param_from_models(
    input_dbf, model_dict, "BCC_A2", constituent_array
)
write_xml_atomic(input_db_file, input_dbf)


phase_model_file = impresources.files("libreCalphad.databases") / "phase_models.json"
with open(phase_model_file, "r") as f:
    phase_models = json.load(f)

reload(espei)
dbf = espei.generate_parameters(
    phase_models, datasets, "LCRefState", "linear", dbf=input_dbf
)
db_file = impresources.files("libreCalphad.databases") / "LC-steels-thermo.xml"
write_xml_atomic(db_file, dbf)

# now let's calculate some stuffs
H298 = (
    calculate(dbf, components, "BCC_A2", T=298.15, P=101325, N=1, output="HM")
    .HM.squeeze()
    .values
)
S298 = (
    calculate(dbf, components, "BCC_A2", T=298.15, P=101325, N=1, output="SM")
    .SM.squeeze()
    .values
)
LCSER_json = impresources.files("refstate") / "LCSERparams.json"
with open(LCSER_json, "r") as f:
    LCSER_dict = json.load(f)
LCSER_dict["FE"] = {
    "phase": phase[0],
    "mass": 55.845,
    "H298": float(H298),
    "S298": float(S298),
}

write_json_atomic(LCSER_json, LCSER_dict, indent=4)

# Reload ESPEI to use his new refstate data
# doesn't seem to work
reload(espei)

melt_calc_HM = calculate(
    dbf, components, phase, T=T_melt - 0.01, P=101325, N=1, output="HM"
)
melt_calc_SM = calculate(
    dbf, components, phase, T=T_melt - 0.01, P=101325, N=1, output="SM"
)
melt_calc_CPM = calculate(
    dbf, components, phase, T=T_melt - 0.01, P=101325, N=1, output="heat_capacity"
)
print(f"Melt HM={melt_calc_HM.HM.squeeze().values}")
print(f"Melt SM={melt_calc_SM.SM.squeeze().values}")
print(f"Melt CPM={melt_calc_CPM.heat_capacity.squeeze().values}")

with open(param_input_file, "r") as f:
    model_dict_input = json.load(f)
melt_HM_min = calculate_transition_energies(dbf, components, phase, T_melt, "HM")
print(f"Melt enthalpy offset required = {melt_HM_min.x[0]} J/mol-formula")
# model_dict_input[phase[0]]["melt"]["solid_enthalpy"][0] = (
#     model_dict_input[phase[0]]["melt"]["solid_enthalpy"][0] + melt_HM_min.x[0]
# )
melt_SM_min = calculate_transition_energies(dbf, components, phase, T_melt, "SM")
print(f"Melt entropy offset required = {melt_SM_min.x[0]} J/mol-K-formula")
# model_dict_input[phase[0]]["melt"]["solid_entropy"][0] = (
#     model_dict_input[phase[0]]["melt"]["solid_entropy"][0] + melt_SM_min.x[0]
# )
write_json_atomic(param_input_file, model_dict_input, indent=4)
# Plot CPM
query = (
    (where("phases") == phase)
    & (where("components") == components)
    & (where("output") == "CPM")
)
search_results = datasets.search(query)
phases = ["BCC_A2", "FCC_A1", "GAS", "LIQUID"]
fig, ax = plt.subplots(figsize=(8, 6))
plot_calculated_heat_capacity(
    dbf, components, phases, {v.T: (0, 2500, 2), v.P: 101325, v.N: 1}, fig=fig, ax=ax
)
fig.savefig(FE_DIR / "CPM-CALC-all_phases.png")
plt.close()

fig, ax = plt.subplots(figsize=(8, 6))
plot_calculated_heat_capacity(
    dbf,
    components,
    ["BCC_A2"],
    {v.T: (0, 2500, 2), v.P: 101325, v.N: 1},
    datasets=search_results,
    fig=fig,
    ax=ax,
)
plt.savefig(FE_DIR / f"CPM-CALC-FE-{phase[0]}.png")
plt.close()

# Enthalpy plotting

query = (
    (where("phases") == phase)
    & (where("components") == components)
    & (where("output") == "HM")
)
search_results = datasets.search(query)


enthalpy_df = pd.DataFrame()
for result in search_results:
    res_dict = {
        "T": result["conditions"]["T"],
        "HM_meas": np.array(result["values"]).squeeze(),
        "reference": result["reference"],
    }
    enthalpy_calc_arr = np.array([])
    for temp in result["conditions"]["T"]:
        enthalpy_calc = calculate(
            dbf, components, phase, T=temp, P=101325, N=1, output="HM"
        )
        enthalpy_calc_arr = np.append(
            enthalpy_calc_arr, enthalpy_calc.HM.squeeze().values
        )
    res_dict["HM_calc"] = enthalpy_calc_arr

    if enthalpy_df.empty:
        enthalpy_df = pd.DataFrame(res_dict)
    else:
        enthalpy_df = pd.concat(
            [enthalpy_df, pd.DataFrame(res_dict)], ignore_index=True
        )
enthalpy_df["HM_error"] = enthalpy_df["HM_meas"] - enthalpy_df["HM_calc"]
hm_fits = calculate_offset(enthalpy_df["T"], enthalpy_df["HM_error"])
print(
    f"Enthalpy calculation is {hm_fits[0][0]} J/mol-formula different than measurements."
)

query = (
    (where("phases") == phase)
    & (where("components") == components)
    & (where("output") == "DH")
)
search_results = datasets.search(query)

for result in search_results:
    res_dict = {
        "T": result["conditions"]["T"],
        "HM_meas": np.array(result["values"]).squeeze() - H298,
        "reference": result["reference"],
    }
    enthalpy_calc_arr = np.array([])
    for temp in result["conditions"]["T"]:
        enthalpy_calc = calculate(
            dbf, components, phase, T=temp, P=101325, N=1, output="HM"
        )
        enthalpy_calc_arr = np.append(
            enthalpy_calc_arr, enthalpy_calc.HM.squeeze().values - H298
        )
    res_dict["HM_calc"] = enthalpy_calc_arr

    if enthalpy_df.empty:
        enthalpy_df = pd.DataFrame(res_dict)
    else:
        enthalpy_df = pd.concat(
            [enthalpy_df, pd.DataFrame(res_dict)], ignore_index=True
        )

fig, ax = plt.subplots()
calc_res = calculate(
    dbf,
    components,
    phase,
    T=(0.5, np.max(enthalpy_df["T"]) + 200, 2),
    P=101325,
    N=1,
    output="HM",
)
ax.plot(calc_res.T, calc_res.HM.squeeze())
sns.scatterplot(enthalpy_df, x="T", y="HM_meas", hue="reference", ax=ax)
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Enthalpy (J/mol-formula)")
ax.legend()
fig.tight_layout()
plt.savefig(FE_DIR / f"HM-CALC-FE-{phase[0]}.png")
plt.close()

parity_array = np.linspace(
    np.min(enthalpy_df["HM_meas"]) - 100, np.max(enthalpy_df["HM_meas"]) + 100
)
fig, ax = plt.subplots()
sns.scatterplot(enthalpy_df, x="HM_meas", y="HM_calc", hue="reference", ax=ax)
ax.plot(parity_array, parity_array)
ax.set_xlabel("Measured Enthalpy (J/mol-formula)")
ax.set_ylabel("Calculated Enthalpy (J/mol-formula)")
ax.legend()
fig.tight_layout()
plt.savefig(FE_DIR / f"HM-parity_plot-FE-{phase[0]}.png")
plt.close()

fig, ax = plt.subplots()
sns.scatterplot(enthalpy_df, x="T", y="HM_error", hue="reference", ax=ax)
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Enthalpy Error (J/mol-formula)")
ax.legend()
fig.tight_layout()
plt.savefig(FE_DIR / f"HM-error_plot-FE-{phase[0]}.png")
plt.close()

# Entropy plotting

entropy_df = pd.DataFrame()
query = (
    (where("phases") == phase)
    & (where("components") == components)
    & (where("output") == "SM")
)
search_results = datasets.search(query)

fig, ax = plt.subplots()
calc_res = calculate(
    dbf, components, phase, T=(0.5, 2000, 2), P=101325, N=1, output="SM"
)
ax.plot(calc_res.T, calc_res.SM.squeeze())
for result in search_results:
    res_dict = {
        "T": result["conditions"]["T"],
        "SM_meas": np.array(result["values"]).squeeze(),
        "reference": result["reference"],
    }
    entropy_calc_arr = np.array([])
    for temp in result["conditions"]["T"]:
        entropy_calc = calculate(
            dbf, components, phase, T=temp, P=101325, N=1, output="SM"
        )
        entropy_calc_arr = np.append(entropy_calc_arr, entropy_calc.SM.squeeze().values)
    res_dict["SM_calc"] = entropy_calc_arr

    if entropy_df.empty:
        entropy_df = pd.DataFrame(res_dict)
    else:
        entropy_df = pd.concat([entropy_df, pd.DataFrame(res_dict)], ignore_index=True)
entropy_df["SM_error"] = entropy_df["SM_meas"] - entropy_df["SM_calc"]
sm_fits = calculate_offset(entropy_df["T"], entropy_df["SM_error"])
print(
    f"Entropy calculation is {sm_fits[0][0]} J/mol-K-formula different than measurements."
)
query = (
    (where("phases") == phase)
    & (where("components") == components)
    & (where("output") == "DS")
)
search_results = datasets.search(query)

for result in search_results:
    res_dict = {
        "T": result["conditions"]["T"],
        "SM_meas": np.array(result["values"]).squeeze() + S298,
        "reference": result["reference"],
    }
    entropy_calc_arr = np.array([])
    for temp in result["conditions"]["T"]:
        entropy_calc = calculate(
            dbf, components, phase, T=temp, P=101325, N=1, output="SM"
        )
        entropy_calc_arr = np.append(entropy_calc_arr, entropy_calc.SM.squeeze().values)
    res_dict["SM_calc"] = entropy_calc_arr

    if entropy_df.empty:
        entropy_df = pd.DataFrame(res_dict)
    else:
        entropy_df = pd.concat([entropy_df, pd.DataFrame(res_dict)], ignore_index=True)


fig, ax = plt.subplots()
sns.scatterplot(entropy_df, x="T", y="SM_meas", hue="reference", ax=ax)
ax.plot(calc_res.T, calc_res.SM.squeeze())
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Entropy (J/mol-formula-K)")
ax.legend()
fig.tight_layout()
plt.savefig(FE_DIR / f"SM-CALC-FE-{phase[0]}.png")

fig, ax = plt.subplots()
sns.scatterplot(entropy_df, x="T", y="SM_error", hue="reference", ax=ax)
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Enthalpy Error (J/mol-K-formula)")
ax.legend()
fig.tight_layout()
plt.savefig(FE_DIR / f"SM-error_plot-FE-{phase[0]}.png")
plt.close()

# Gibbs plotting
query = (
    (where("phases") == phase)
    & (where("components") == components)
    & (where("output") == "GM")
)
search_results = datasets.search(query)
calc_res = calculate(
    dbf, components, phase, T=(0.5, 2000, 2), P=101325, N=1, output="GM"
)

fig, ax = plt.subplots()
for result in search_results:
    ax.scatter(
        result["conditions"]["T"],
        np.array(result["values"]).squeeze(),
        label=result["reference"],
    )
ax.plot(calc_res.T, calc_res.GM.squeeze())
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Gibbs energy (J/mol-formula)")
ax.legend()
fig.tight_layout()
fig.savefig(FE_DIR / f"GM-CALC-{phase[0]}.png")

fig, ax = plt.subplots(figsize=(6, 4))
conditions = {v.T: (0.5, 4000, 5), v.P: 101325, v.N: 1}
plot_calculated_gibbs_energies(
    dbf, ["FE", "VA"], phases, conditions, print_transition_temps=True, fig=fig, ax=ax
)
fig.savefig(FE_DIR / "GM-CALC-all_phases.png")
plt.close()

# BCC_A2 - FCC_A1
dg_phases = ["BCC_A2", "FCC_A1"]
# DG
dg_conditions = {v.T: (0.5, 2000, 2), v.P: 101325, v.N: 1}
fig, ax = plt.subplots()
plot_delta_energies(
    dbf, components, dg_phases, dg_conditions, datasets, output="GM", fig=fig, ax=ax
)
plt.savefig(FE_DIR / "DG-BCC_A2-FCC_A1.png")
plt.close()

# DH data
fig, ax = plt.subplots()
plot_delta_energies(
    dbf, components, dg_phases, conditions, datasets, output="HM", fig=fig, ax=ax
)
plt.savefig(FE_DIR / "DH-BCC_A2-FCC_A1.png")
plt.close()

# error_df = pd.DataFrame(error_dict)
fig, ax = plt.subplots()
# sns.scatterplot(data=error_df, x="T", y="DH_error", hue="reference")
# ax.set_xlabel("Temperature (K)")
# ax.set_ylabel(
#     r"Error in $\Delta H^{\mathrm{\alpha} \rightarrow \mathrm{\gamma}}$ (J/mol)"
# )
# ax.legend()
# fig.tight_layout()
plot_delta_energies(
    dbf,
    components,
    dg_phases,
    conditions,
    datasets,
    output="HM",
    error=True,
    fig=fig,
    ax=ax,
)
plt.savefig(FE_DIR / "DH-error-BCC_A2-FCC_A1.png")
plt.close()

# melting point
"""
TODO: create a function to fine-tune the enthalpy and entropy offsets (E0) for each phase so that I
can dial in the transition temperatures as close as possible.

I think this will just require a single initial calculation of enthalpy and entropy for each phase in the transition and then a minimization of the energy differences by adjusting each phase enthalpy and entropy.

I think I can simultaneously adjust this for multiple phases to get as close as possible for a given CPM fit of each phase.
"""


def _solve_for_HM_SM_offsets(x, dbf, components, transition_list, phase_dict):
    # x[0]: phases[0] HM offset
    # x[1]: phases[0] SM offset
    # x[2]: phases[1] HM offset
    # x[3]: phases[1] SM offset
    # x[n-1]: phases[n] HM offset
    # x[n]: phases[n] SM offset
    gibbs_diffs = []
    for transition_dict in transition_list:
        conditions = transition_dict["conditions"]
        phases = transition_dict["phases"]
        gibbs_energies = []
        for i in range(len(phases)):
            phase = phases[i]
            phase_energies = []
            phase_idx = phase_dict[phase]["x_idx"]

            gibbs_energies.append(
                transition_dict[phase]["HM"]
                + x[phase_idx[0]]
                - conditions[v.T] * (transition_dict[phase]["SM"] + x[phase_idx[1]])
            )
            phase_dict[phase]["HM_offset"] = x[phase_idx[0]]
            phase_dict[phase]["SM_offset"] = x[phase_idx[1]]
            phase_dict[phase]["GM"] = gibbs_energies[i]
        if len(gibbs_energies) == 2:
            gibbs_diffs.append(np.abs(gibbs_energies[0] - gibbs_energies[1]))
        else:
            raise NotImplementedError(
                f"Solving for transitions of {len(gibbs_energies)} phases not yet implemented"
            )
    return np.sqrt(np.mean(np.square(gibbs_diffs)))


transition_list = [
    {"conditions": {v.T: 1185, v.N: 1, v.P: 101325}, "phases": ["BCC_A2", "FCC_A1"]},
    {"conditions": {v.T: 1667, v.N: 1, v.P: 101325}, "phases": ["BCC_A2", "FCC_A1"]},
    {"conditions": {v.T: 1811, v.N: 1, v.P: 101325}, "phases": ["BCC_A2", "LIQUID"]},
    {"conditions": {v.T: 3132, v.N: 1, v.P: 101325}, "phases": ["LIQUID", "GAS"]},
]


phase_dict = {}
bounds = []
for transition_dict in transition_list:
    phases = transition_dict["phases"]
    conditions = transition_dict["conditions"]
    for phase in phases:
        transition_dict[phase] = {"HM": 0, "SM": 0}
        if phase not in list(phase_dict.keys()):
            phase_dict[phase] = {
                "x_idx": [
                    2 * len(list(phase_dict.keys())),
                    2 * len(list(phase_dict.keys())) + 1,
                ]
            }
            bounds.append((-np.inf, np.inf))
            bounds.append((-np.inf, np.inf))
        for energy in ["HM", "SM"]:
            calc_res = calculate(
                dbf,
                components,
                phase,
                T=conditions[v.T],
                P=conditions[v.P],
                N=conditions[v.N],
                output=energy,
            )
            transition_dict[phase][energy] = getattr(calc_res, energy).values.squeeze()

x0 = np.zeros(2 * len(list(phase_dict.keys())))
min_fits = minimize(
    _solve_for_HM_SM_offsets,
    x0=x0,
    args=(dbf, components, transition_list, phase_dict),
    method="Nelder-Mead",
    options={"adaptive": True, "disp": True},
)
# min_fits = gp_minimize(_solve_for_HM_SM_offsets, bounds, acq_func="EI", x0=x0)

print(min_fits)
print(phase_dict)
with open(param_input_file, "r") as f:
    model_dict_input = json.load(f)
for phase, values in phase_dict.items():
    offset_dict = model_dict_input[phase]["offset"]
    for energy in ["HM", "SM"]:
        offset_list = offset_dict[energy]
        if f"{energy}_increment" in list(offset_dict.keys()):
            last_inc = offset_dict[f"{energy}_increment"]
        else:
            last_inc = 0
        if last_inc == phase_dict[phase][f"{energy}_offset"]:
            # need to run the script again to update the calcs
            continue
        else:
            offset_dict[energy] = [
                offset_list[0] + phase_dict[phase][f"{energy}_offset"],
                "fix",
            ]
            offset_dict[f"{energy}_increment"] = phase_dict[phase][f"{energy}_offset"]
write_json_atomic(param_input_file, model_dict_input, indent=4)
