"""Fresh-process LCRefState generation worker; invoked only by unary_trial."""

import json
import os
from pathlib import Path
import sys


def generate(stage: Path) -> None:
    # The disposable plugin is an exact copy of caller-selected trusted source,
    # with its own registry/SER resources and entry-point metadata. Never import
    # the installed plugin first or refresh a parent process's cached bindings.
    sys.path.insert(0, str(stage / "plugin"))
    from importlib import metadata

    entry_points = metadata.entry_points
    staged = metadata.EntryPoints([
        ep for distribution in metadata.distributions(path=[str(stage / "plugin")])
        for ep in distribution.entry_points if ep.group == "espei.reference_states"
    ])
    if len(staged) != 1 or next(iter(staged)).name != "LCRefState":
        raise RuntimeError("Expected one explicitly staged LCRefState entry point.")

    def selected_entry_points(*args, **kwargs):
        if not args and kwargs.get("group") == "espei.reference_states":
            return staged
        return entry_points(*args, **kwargs)

    # Scope reference discovery to the explicitly supplied plugin. Unrelated
    # installed reference plugins must not influence this isolated trial.
    metadata.entry_points = selected_entry_points
    try:
        import espei
    finally:
        metadata.entry_points = entry_points
    import espei.refdata
    import refstate
    import symengine as se
    from espei.utils import PickleableTinyDB
    from pycalphad import Database
    from tinydb import where
    from tinydb.storages import MemoryStorage

    from libreCalphad.atomic_io import write_json_atomic, write_xml_atomic
    from libreCalphad.databases.db_utils import upsert_db_param_from_models
    from libreCalphad.fitting.thermochemical import evaluate_unary_rows

    if Path(refstate.__file__).resolve() != (stage / "plugin/refstate.py").resolve():
        raise RuntimeError("LCRefState did not load from the disposable plugin copy.")
    for name in ("LCRefState", "LCRefStateStable", "LCRefStateSER"):
        if getattr(espei.refdata, name) is not getattr(refstate, name):
            raise RuntimeError(f"ESPEI is not bound to the staged plugin's {name}.")
    spec = json.loads((stage / "specification.json").read_text())
    element, phase = spec["element"], spec["phase"]
    models = json.loads((stage / "models.json").read_text())
    dbf = Database(stage.parent / "inputs/seed.xml")
    configuration = spec["configuration"]
    species = {s.name: s for s in dbf.species}
    array = tuple((species[name],) for name in configuration)
    if set(dbf.elements) - {element, "VA"}:
        raise ValueError("Initial trial generation supports unary-element seeds only.")
    target = dbf.phases[phase]
    if ([list(sorted(s.name for s in row)) for row in target.constituents] !=
        [[name] for name in configuration] or
        list(target.sublattices) != spec["site_ratios"]):
        raise ValueError("Seed phase must match the declared unary target/basis.")
    if "xiong" in models:
        hints = target.model_hints
        if (hints.get("ihj_magnetic_structure_factor") != models["xiong"]["p"][0] or
            hints.get("ihj_magnetic_afm_factor") != 0):
            raise ValueError(
                "Seed magnetic hints do not match Xiong; hints are not changed."
            )
    query = ((where("phase_name") == phase) &
             (where("constituent_array") == array))
    existing = dbf.search(query)
    allowed = set()
    if "einstein" in models:
        allowed.add("THETA")
    if "xiong" in models:
        allowed.update({"beta": "BMAGN", "Tc": "TC", "Tn": "NT"}[key]
                       for key in models["xiong"] if key != "p")
    for kind in ("THETA", "BMAGN", "TC", "NT", "GD"):
        matches = [row for row in existing if row["parameter_type"] == kind]
        if matches and kind not in allowed:
            raise ValueError(
                f"Undeclared native contribution {kind}; refusing stale seed."
            )
        if len(matches) > 1 or any(row["parameter_order"] != 0 for row in matches):
            raise ValueError(
                f"Ambiguous native records for {kind}; seed review required."
            )
    upsert_db_param_from_models(dbf, models, phase, array)
    write_xml_atomic(stage / "native-seed.xml", dbf)
    # Explicitly refresh ONLY this target's unary G and stable symbol in a copy.
    # ESPEI itself assigns the new unary G through the LCRefState alias; we never
    # write an integrated unary G directly. Preserve phase hints and SER entries.
    g_query = query & (where("parameter_type") == "G")
    removed = len(dbf.search(g_query))
    dbf._parameters.remove(g_query)
    stable_symbol = "GHSER" + (element * 2)[:2]
    removed_symbol = stable_symbol in dbf.symbols
    dbf.symbols.pop(stable_symbol, None)
    phase_models = {
        "components": spec["components"], "phases": {phase: {
            "sublattice_model": [[name] for name in configuration],
            "sublattice_site_ratios": spec["site_ratios"],
        }},
    }
    datasets = PickleableTinyDB(storage=MemoryStorage)
    try:
        generated = espei.generate_parameters(
            phase_models, datasets, "LCRefState", "linear", dbf=dbf,
        )
    finally:
        datasets.close()
    if generated.symbols[stable_symbol] != refstate.LCRefStateStable[element]:
        raise RuntimeError("Generated stable symbol differs from staged plugin.")
    g_records = generated.search(g_query)
    if len(g_records) != 1:
        raise RuntimeError("Expected exactly one generated target unary G.")
    phase_symbol = "G" + phase[:3] + element
    nonvacancy_atoms = sum(sites for name, sites in zip(
        configuration, target.sublattices
    ) if name != "VA")
    if (generated.symbols.get(phase_symbol) != refstate.LCRefState[element, phase] or
        g_records[0]["parameter"] != nonvacancy_atoms * se.Symbol(phase_symbol)):
        raise RuntimeError(
            "Generated unary G is not the staged phase reference: "
            f"symbol={generated.symbols.get(phase_symbol)!r}; "
            f"expected={refstate.LCRefState[element, phase]!r}; "
            f"parameter={g_records[0]['parameter']!r}."
        )
    # Evaluate before XML serialization and after loading the saved artifact.
    rows = json.loads((stage.parent / "observations.json").read_text())
    grid = [{"output": output, "temperature": t, "pressure": spec["pressure"],
             "observed": 0.0, "reference_temperature": None,
             "source": "evaluation_grid", "reference": "not experimental"}
            for output in ("CPM", "GM", "HM", "SM") for t in spec["grid"]]
    before = evaluate_unary_rows(generated, rows + grid, phase=phase,
                                 components=spec["components"])
    write_xml_atomic(stage / "database.xml", generated)
    after = evaluate_unary_rows(Database(stage / "database.xml"), rows + grid,
                                phase=phase, components=spec["components"])
    differences = [abs(a["predicted"] - b["predicted"])
                   for a, b in zip(before, after) if a["predicted"] is not None]
    roundtrip_by_output = {}
    for output in ("CPM", "GM", "HM", "SM", "DH", "DS"):
        errors = [abs(a["predicted"] - b["predicted"])
                  for a, b in zip(before, after)
                  if a["output"] == output and a["predicted"] is not None]
        roundtrip_by_output[output] = {
            "point_count": len(errors), "max_absolute_difference":
            max(errors, default=None),
        }
    write_json_atomic(stage / "evaluation.json", {
        "rows": after[:len(rows)], "grid": after[len(rows):],
        "roundtrip": {
            "point_count": len(differences),
            "by_output": roundtrip_by_output,
            "before": [row["predicted"] for row in before],
            "after": [row["predicted"] for row in after],
        },
        "generation": {"reference_state": "LCRefState", "fresh_process": True,
                       "process_id": os.getpid(),
                       "staged_plugin_bindings": True,
                       "reference_plugin_scope": "selected_staged_plugin_only",
                       "removed_target_G_records": removed,
                       "replaced_stable_symbol": removed_symbol,
                       "seed_SER": generated.refstates.get(element),
                       "plugin_SER": refstate.LCRefStateSER.get(element),
                       "phase_hints": target.model_hints,
                       "datasets_used_for_ESPEI_fitting": 0},
    }, indent=2, allow_nan=False)


if __name__ == "__main__":
    generate(Path(sys.argv[1]).resolve())
