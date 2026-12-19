"""
Functions to help make useful plots.
"""

import libreCalphad.models.heat_capacity as hc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycalphad import calculate, Database, equilibrium, variables as v
from pycalphad.plot.utils import phase_legend
import seaborn as sns
from tinydb import database, where


def plot_delta_energies(
    dbf: Database,
    components: list[str],
    phases: list[str],
    conditions: dict[v.StateVariable, float | list[float] | tuple[float]],
    datasets: database.TinyDB,
    output: str,
    error: bool = False,
    fig: plt.Figure | None = None,
    ax: plt.Axes | None = None,
):
    """
    Function to plot DG, DH, or DS values.
    """
    if output == "GM":
        output_delta = "DG"
    elif output == "HM":
        output_delta = "DH"
    elif output == "SM":
        output_delta = "DS"
    else:
        raise ValueError(f"Unknown energy output {output} passed.")
    query = (
        (where("phases") == phases)
        & (where("components") == components)
        & (where("output") == f"{output_delta}-{phases[0]}-{phases[1]}")
    )
    search_results = datasets.search(query)
    inv_query = (
        (where("phases") == phases)
        & (where("components") == components)
        & (where("output") == f"{output_delta}-{phases[1]}-{phases[0]}")
    )
    inv_search_results = datasets.search(inv_query)

    if all([fig is None, ax is None]):
        fig, ax = plt.subplots()
    p1_calc = calculate(
        dbf,
        components,
        phases[0],
        T=conditions[v.T],
        P=conditions[v.P],
        N=conditions[v.N],
        output=output,
    )
    p2_calc = calculate(
        dbf,
        components,
        phases[1],
        T=conditions[v.T],
        P=conditions[v.P],
        N=conditions[v.N],
        output=output,
    )

    if not error:
        p1_vals = getattr(p1_calc, output).squeeze()
        p2_vals = getattr(p2_calc, output).squeeze()
        ax.plot(p1_calc.T, (p2_vals - p1_vals))
    output_dict = {"T": [], "output": [], "reference": []}
    for result in search_results:
        if error:
            for i in range(len(result["values"][0])):
                if isinstance(result["conditions"]["T"], float):
                    temp = result["conditions"]["T"]
                else:
                    temp = result["conditions"]["T"][i]
                delta = result["values"][0][i][0]
                this_i_p1_calc = calculate(
                    dbf,
                    components,
                    phases[0],
                    T=temp,
                    P=conditions[v.P],
                    N=conditions[v.N],
                    output=output,
                )
                this_i_p2_calc = calculate(
                    dbf,
                    components,
                    phases[1],
                    T=temp,
                    P=conditions[v.P],
                    N=conditions[v.N],
                    output=output,
                )
                this_i_err = (
                    getattr(this_i_p2_calc, output).squeeze()
                    - getattr(this_i_p1_calc, output).squeeze()
                ).values - delta
                output_dict["T"].append(temp)
                output_dict["output"].append(this_i_err)
                output_dict["reference"].append(result["reference"])
        else:
            output_dict["T"].extend(result["conditions"]["T"])
            if (
                isinstance(result["conditions"]["T"], float)
                or len(result["conditions"]["T"]) == 1
            ):
                output_dict["output"].append(result["values"][0][0][0])
                output_dict["reference"].append(result["reference"])
            else:
                try:
                    output_dict["output"].extend(np.array(result["values"]).squeeze())
                    output_dict["reference"].extend(
                        [result["reference"] for i in result["conditions"]["T"]]
                    )
                except (IndexError, TypeError, ValueError) as exc:
                    raise ValueError(
                        "Unable to plot delta-energy dataset with reference "
                        f"{result['reference']!r} for phases {phases!r}. "
                        "Expected values compatible with the temperature conditions."
                    ) from exc
    for result in inv_search_results:
        if error:
            for i in range(len(result["values"][0])):
                if isinstance(result["conditions"]["T"], float):
                    temp = result["conditions"]["T"]
                else:
                    temp = result["conditions"]["T"][i]
                delta = -result["values"][0][i][0]
                this_i_p1_calc = calculate(
                    dbf,
                    components,
                    phases[0],
                    T=temp,
                    P=conditions[v.P],
                    N=conditions[v.N],
                    output=output,
                )
                this_i_p2_calc = calculate(
                    dbf,
                    components,
                    phases[1],
                    T=temp,
                    P=conditions[v.P],
                    N=conditions[v.N],
                    output=output,
                )
                this_i_err = (
                    getattr(this_i_p2_calc, output).squeeze()
                    - getattr(this_i_p1_calc, output).squeeze()
                ).values - delta
                output_dict["T"].append(temp)
                output_dict["output"].append(this_i_err)
                output_dict["reference"].append(result["reference"])
                # ax.scatter(temp, this_i_err, label=result["reference"])
        else:
            if (
                isinstance(result["conditions"]["T"], float)
                or len(result["conditions"]["T"]) == 1
            ):
                output_dict["T"].append(result["conditions"]["T"])
                output_dict["output"].append(-np.array(result["values"]).squeeze())
                output_dict["reference"].append(result["reference"])
            else:
                try:
                    output_dict["T"].extend(result["conditions"]["T"])
                    output_dict["output"].extend(-np.array(result["values"]).squeeze())
                    output_dict["reference"].extend(
                        [result["reference"] for i in result["conditions"]["T"]]
                    )
                except (IndexError, TypeError, ValueError) as exc:
                    raise ValueError(
                        "Unable to plot inverse delta-energy dataset with reference "
                        f"{result['reference']!r} for phases {phases!r}. "
                        "Expected values compatible with the temperature conditions."
                    ) from exc

    output_df = pd.DataFrame(output_dict)
    sns.scatterplot(data=output_df, x="T", y="output", hue="reference", ax=ax)

    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(
        r"$\Delta output^{\mathrm{alpha} \rightarrow \mathrm{gamma}}$ (J/mol)".replace(
            "output", output
        )
        .replace("alpha", phases[0])
        .replace("gamma", phases[1])
    )
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_heat_capacity_from_models(
    model_dict: dict[str, list[float | int] | str],
    datasets: database.TinyDB,
    phase: list[str] | None = None,
    components: list[str] | None = None,
    fig: plt.Figure | None = None,
    ax: plt.Axes | None = None,
):
    """
    Function to plot modeled heat capacity versus provided datasets. The provided datasets can either be a query containing the datasets you want to plot or, if the phase and components are provided as keyword arguments, the query will be run.

    Symbolic curves use named coefficient values, ignoring symbols/variable_values
    caches, with the same named binding as Cp fitting and candidate predictions.
    Two-state curves share expression-named binding with the Gibbs/GD helpers;
    their expression is a Gibbs difference, not a Cp expression.
    """
    function_dict = {
        "bcm": hc._bent_cable_Cp,
        "debye": hc._debye_Cp,
        "einstein": hc._einstein_Cp,
        "holzapfel": hc._holzapfel_debye_Cp,
        "linear": hc._linear_Cp,
        "symbolic": hc._symbolic_Cp,
        "two-state": hc._twostate_Cp,
        "xiong": hc._xiong_Cp,
    }

    if not isinstance(datasets, list):
        # Need to construct a query
        query = (
            (where("phases") == phase)
            & (where("components") == components)
            & (where("output") == "CPM")
        )
        search_results = datasets.search(query)
    else:
        search_results = datasets.copy()

    exp_df = pd.DataFrame()
    for dataset in search_results:
        data_dict = {
            "T": dataset["conditions"]["T"],
            "CPM": np.array(dataset["values"]).squeeze(),
            "reference": dataset["reference"],
        }
        exp_df = pd.concat([exp_df, pd.DataFrame(data_dict)])
    df_model = pd.DataFrame()
    temp_array = np.linspace(0, np.max(exp_df["T"]) + 500, num=1000)
    melt = None
    breaks = {}
    if "melt" in model_dict:
        from libreCalphad.fitting.heat_capacity import named_heat_capacity_coefficients

        hc._melt_inputs(model_dict)
        named = named_heat_capacity_coefficients(model_dict)
        fixed = {
            model: {**params, **{name: [value, "fix"] for name, value in named[model].items()}}
            for model, params in model_dict.items()
        }
        melt = hc._derive_melt_continuation(fixed)
        T_melt, T_high = melt["T_melt"], melt["T_high"]
        breaks = {
            name: [bound for bound in params.get("temp_bounds", ()) if 0 < bound < T_melt]
            for name, params in fixed.items() if name.startswith("symbolic")
        }
        if "xiong" in fixed and fixed["xiong"]["beta"][0] > 0:
            magnetic = fixed["xiong"]
            critical = magnetic["Tc" if "Tc" in magnetic else "Tn"][0]
            breaks["xiong"] = [critical]
        breaks["combined"] = sorted({knot for knots in breaks.values() for knot in knots})
        temp_array = np.unique(np.r_[
            np.linspace(0, max(temp_array[-1], T_high), num=1000), T_melt, T_high,
        ])
        solid = temp_array <= T_melt
    combined_Cp = np.zeros(len(temp_array))

    for model, params in model_dict.items():
        keyword_args = {"T_arr": temp_array}
        cpm_dict = {"T": temp_array, "model": model}
        if "symbolic" in model:
            keyword_args["expression"] = params["expression"]
            if "temp_bounds" in params:
                keyword_args["temp_bounds"] = params["temp_bounds"]
            keyword_args["coefficients"] = {
                name: instruction[0]
                for name, instruction in hc._symbolic_model_parameters(
                    params, model
                ).items()
            }
            if melt:
                keyword_args["T_arr"] = temp_array[solid]
                model_Cp = np.zeros_like(temp_array)
                model_Cp[solid] = hc._symbolic_Cp(**keyword_args)
            else:
                model_Cp = hc._symbolic_Cp(**keyword_args)
        elif model in ("offset", "melt"):
            continue
        elif model == "debye_quadrature":
            model_Cp = hc._debye_quadrature_Cp(temp_array, *hc.quadrature_block(model_dict))
        elif model == "two-state":
            model_Cp = hc._twostate_Cp(**keyword_args, **params)
        else:
            for kwarg, value in params.items():
                name = "thetaD" if model == "holzapfel" and kwarg == "theta" else kwarg
                keyword_args[name] = value[0]
            model_Cp = function_dict[model](**keyword_args)
        cpm_dict["CPM"] = model_Cp
        curve = pd.DataFrame(cpm_dict)
        if melt and model.startswith("symbolic"):
            curve = curve.loc[solid]
        df_model = pd.concat([df_model, curve], ignore_index=True)
        if melt is None:
            combined_Cp = combined_Cp + model_Cp
    if melt:
        upper = temp_array >= T_melt
        df_model = pd.concat([df_model, pd.DataFrame({
            "T": temp_array[upper], "model": "melt",
            "CPM": hc._melt_Cp(temp_array[upper], T_melt, **melt["coefficients"]),
        })], ignore_index=True)
        combined_Cp = hc.evaluate_fixed_heat_capacity(temp_array, fixed)
    cpm_dict = {"T": temp_array, "model": "combined", "CPM": combined_Cp}
    df_model = pd.concat([df_model, pd.DataFrame(cpm_dict)], ignore_index=True)

    if fig is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=exp_df, x="T", y="CPM", hue="reference", ax=ax)
    line_options = {}
    if melt:
        df_model["segment"] = 0
        for model, knots in breaks.items():
            rows = df_model["model"] == model
            df_model.loc[rows, "segment"] = np.searchsorted(knots, df_model.loc[rows, "T"])
        line_options = {"units": "segment", "estimator": None}
    sns.lineplot(data=df_model, x="T", y="CPM", hue="model", ax=ax, **line_options)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Heat Capacity (J/mol/K)")
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1), ncol=2)
    fig.tight_layout()
    return fig, ax


def plot_calculated_heat_capacity(
    dbf: Database,
    components: list[str],
    phases: list[str],
    conditions: dict[v.StateVariable, float | set[int]],
    datasets: list[dict[str, str]] = None,
    fig=None,
    ax=None,
):
    if all([fig is None, ax is None]):
        fig, ax = plt.subplots(figsize=(8, 6))
    eq_res = equilibrium(dbf, components, phases, conditions, output="heat_capacity")
    search_results = None
    for phase in phases:
        cpm_res = calculate(
            dbf,
            components,
            phase,
            T=conditions[v.T],
            P=conditions[v.P],
            N=1,
            output="heat_capacity",
        )
        ax.plot(cpm_res.T, cpm_res.heat_capacity.squeeze(), label=phase)
        if datasets is not None:
            if not isinstance(datasets, list):
                query = (
                    (where("phases") == phase)
                    & (where("components") == components)
                    & (where("output") == "CPM")
                )
                search_results = datasets.search(query)
            else:
                search_results = datasets
            if search_results is not None:
                for result in search_results:
                    ax.scatter(
                        result["conditions"]["T"],
                        np.array(result["values"]).squeeze(),
                        label=result["reference"],
                    )

    if len(phases) > 1:
        ax.plot(eq_res.T, eq_res.heat_capacity.squeeze(), label="equilibrium")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_calculated_gibbs_energies(
    dbf,
    components,
    phases,
    conditions,
    datasets=None,
    print_transition_temps=False,
    fig=None,
    ax=None,
):
    if all([fig is None, ax is None]):
        fig, ax = plt.subplots(figsize=(8, 6))
    eq_res = equilibrium(dbf, components, phases, conditions)
    if print_transition_temps:
        active_phase = (
            eq_res.where(eq_res.T == eq_res.T[0]).Phase.squeeze().values.flatten()[0]
        )
        print(f"Initial stability {active_phase}")
        for temp in eq_res.T:
            for val in eq_res.where(eq_res.T == temp).Phase.squeeze().values.flatten():
                if val == active_phase:
                    continue
                elif isinstance(val, str):
                    if val == "":
                        continue
                    else:
                        active_phase = val
                        print(f"Transition to {val} at {temp.T.values} K")
                else:
                    try:
                        np.isnan(val)
                    except TypeError as exc:
                        raise ValueError(
                            f"Unexpected phase value {val!r} at temperature "
                            f"{temp.T.values!r}."
                        ) from exc
    search_results = None
    for phase in phases:
        if datasets is not None:
            if not isinstance(datasets, list):
                query = (
                    (where("phases") == [phase])
                    & (where("components") == components)
                    & (where("output") == "GM")
                )
                search_results = datasets.search(query)
        else:
            search_results = datasets
        res = calculate(
            dbf,
            components,
            phase,
            T=conditions[v.T],
            P=conditions[v.P],
            N=conditions[v.N],
        )
        ax.plot(res.T, res.GM.squeeze(), label=phase)
        if search_results is not None:
            for result in search_results:
                ax.scatter(
                    result["conditions"]["T"],
                    np.array(result["values"]).squeeze(),
                    label=f"{phase}-{result['reference']}",
                )

    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Gibbs Energy (J/mol-formula)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig, ax


def step_plot(db, components, conditions, disabled_phases=None, **fig_kw):
    """
    Function to make a step plot.
    """

    if disabled_phases is None:
        disabled_phases = []

    fig, ax = plt.subplots(**fig_kw)

    phases = [phase for phase in list(db.phases.keys()) if phase not in disabled_phases]
    eq = equilibrium(db, components, phases, conditions)
    eq_phases = []
    for entry in eq.Phase.squeeze():
        for phase in entry.values:
            if phase != "" and phase not in eq_phases:
                eq_phases.append(phase)
    phase_handles, phasemap = phase_legend(eq_phases)

    for name in eq_phases:
        phase_indices = np.nonzero(eq.Phase.values == name)
        plt.scatter(
            np.take(eq["T"].values, phase_indices[2]),
            eq.NP.values[phase_indices],
            color=phasemap[name],
        )
        ax.legend(phase_handles, eq_phases, loc="lower right")

    return fig, ax
