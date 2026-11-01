"""LCRefState adapter implementing one staged unary fit in a full database copy.

The transfer core is endmember-generic. Only this producer knows stable-unary
registry/ESPEI conventions. No live writes, refitting, offset fitting, or promotion.
"""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from libreCalphad.atomic_io import write_json_atomic, write_xml_atomic
from libreCalphad.databases.endmember_audit import EndmemberTarget, _require_text
from libreCalphad.databases.endmember_implementation import (
    EndmemberImplementationPlan, apply_endmember_implementation,
    inspect_endmember_symbol_impact, preview_endmember_implementation,
    verify_implementation_roundtrip,
)


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(raw):
    def reject(value):
        raise ValueError(f"Nonfinite report value {value!r} is not supported.")
    return json.loads(raw, parse_constant=reject)


def _trial_inputs(directory, stage, review_reason, acknowledge_nonconverged):
    from libreCalphad.fitting.candidate import (
        CandidateFit, FitObjective, OptimizerDiagnostics,
    )
    from libreCalphad.fitting.unary_trial import _export_models

    _require_text(review_reason, "review_reason")
    if stage not in ("baseline", "corrected"):
        raise ValueError("Select baseline or corrected explicitly.")
    root = Path(directory).resolve()
    if (root / ".incomplete").exists():
        raise ValueError("Trial bundle is incomplete.")
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = _json(manifest_bytes)
    required = {"trial.json", "candidate.json", "offset-fit.json",
                "inputs/source-models.json", "Cp-comparison.json",
                f"{stage}/specification.json", f"{stage}/models.json",
                f"{stage}/plugin/LCRefstates.json", f"{stage}/plugin/LCSERparams.json",
                f"{stage}/plugin/refstate.py", f"{stage}/evaluation.json",
                f"{stage}/database.xml"}
    files = manifest.get("files", {})
    if (not isinstance(files, dict) or manifest.get("completion_status") != "complete"
        or not required <= files.keys()):
        raise ValueError("A complete hash-verified thermochemical trial is required.")
    raw = {}
    for name, evidence in files.items():
        path = root / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or
            not path.resolve().is_relative_to(root) or path.is_symlink() or
            any(p.is_symlink() for p in path.parents if p != root and root in p.parents)
            or not path.is_file()):
            raise ValueError(f"Unsafe trial artifact path: {name}")
        data = path.read_bytes()
        if _hash(data) != evidence.get("sha256"):
            raise ValueError(f"Trial artifact hash verification failed: {name}")
        raw[name] = data
    report = _json(raw["trial.json"])
    snapshot = _json(raw["candidate.json"])
    objective = dict(snapshot["objective"])
    value = objective.pop("value")
    candidate = CandidateFit(
        coefficients=snapshot["coefficients"], objective=FitObjective(**objective),
        objective_value=value, optimizer=OptimizerDiagnostics(**snapshot["optimizer"]),
        predictions=snapshot["predictions"], provenance=snapshot["provenance"],
    )
    if (not candidate.numerically_valid or candidate.to_dict() != snapshot or
        report["candidate_outcome"] != candidate.outcome):
        raise ValueError("Trial candidate is invalid or inconsistent.")
    if candidate.outcome == "not_converged" and acknowledge_nonconverged is not True:
        raise ValueError("Non-converged fit requires implementation acknowledgment.")
    spec = _json(raw[f"{stage}/specification.json"])
    target = report["target"]
    if any(spec.get(k) != v for k, v in target.items()):
        raise ValueError("Trial specification and target do not agree.")
    element, phase = target["element"], target["phase"]
    array = [[name] for name in target["configuration"]]
    if snapshot["provenance"].get("caller", {}).get("target") != {
        "phase": phase, "constituent_array": array,
    }:
        raise ValueError("Candidate target does not match the staged implementation.")
    if (target["stable_symbol"] != "GHSER" + (element * 2)[:2] or
        set(target["components"]) != {element, "VA"} or
        target["configuration"].count(element) != 1 or
        set(target["configuration"]) - {element, "VA"}):
        raise NotImplementedError("This producer supports stable unary trials only.")
    models = _export_models(
        snapshot, json.loads(raw["inputs/source-models.json"])[phase],
    )
    if stage == "corrected":
        offsets = _json(raw["offset-fit.json"])
        if offsets["status"] != "determined" or offsets["rank"] != 2:
            raise ValueError("Corrected implementation requires rank-two offsets.")
        for key, alias in (("HM", "enthalpy"), ("SM", "entropy")):
            delta = offsets["delta_H" if key == "HM" else "delta_S"]
            if type(delta) not in (int, float) or not math.isfinite(delta):
                raise ValueError("Finite named offset coefficients required.")
            offset = models.setdefault("offset", {})
            name = alias if alias in offset else key
            offset[name] = [offset.get(name, [0])[0] + delta, "fix"]
    if models != json.loads(raw[f"{stage}/models.json"]):
        raise ValueError("Staged models do not match named candidate/offset values.")
    if (phase.startswith("BCC") and "xiong" in models
        and models["xiong"]["p"][0] != 0.37):
        raise ValueError("BCC magnetic p must remain fixed at 0.37.")
    registry = json.loads(raw[f"{stage}/plugin/LCRefstates.json"])
    keys = (element, f"{element}-{phase}")
    if (registry.get(keys[0]) != models or
        registry.get(keys[1]) != target["stable_symbol"]):
        raise ValueError("Staged registry does not match the selected models/alias.")
    kinds = ["G"]
    if "einstein" in models:
        kinds.append("THETA")
    if "xiong" in models:
        kinds.extend({"beta": "BMAGN", "Tc": "TC", "Tn": "NT"}[key]
                     for key in models["xiong"] if key != "p")
    plan = EndmemberImplementationPlan(
        target=EndmemberTarget(phase, array), site_ratios=target["site_ratios"],
        parameter_types=kinds,
        absent_parameter_types=sorted(
            {"THETA", "BMAGN", "TC", "NT", "GD"} - set(kinds)
        ),
        symbols=(target["stable_symbol"], "G" + phase[:3] + element),
        registry_keys=keys, normalization_basis=report["normalization_basis"],
        reference_convention=report["reference_convention"],
        review_reason=review_reason,
    )
    if plan.site_ratios[target["configuration"].index(element)] != 1:
        raise NotImplementedError("Unary producer requires one non-vacancy atom.")
    if (not spec["grid"] or any(type(t) not in (int, float) or not math.isfinite(t)
                                or t <= 0 for t in spec["grid"]) or
        type(spec["pressure"]) not in (int, float) or
        not math.isfinite(spec["pressure"]) or spec["pressure"] <= 0):
        raise ValueError("Finite positive staged grid/pressure required.")
    return plan, models, spec, report, raw, manifest_bytes


def plan_unary_trial_implementation(
    trial_directory: str | Path, *, stage: str, review_reason: str,
    acknowledge_nonconverged: bool = False,
) -> EndmemberImplementationPlan:
    """Verify a saved trial and return its explicit transfer scope without writes."""
    return _trial_inputs(
        trial_directory, stage, review_reason, acknowledge_nonconverged,
    )[0]


def _isolated_seed(full, plan, spec):
    from pycalphad import Database
    from libreCalphad.databases.endmember_implementation import (
        _check_phase, _target_record,
    )

    phase = _check_phase(full, plan)
    if any(k in phase.model_hints for k in ("ordered_phase", "disordered_phase")):
        raise NotImplementedError("Ordering coupling needs a separate producer.")
    result = Database()
    result.elements.update(spec["components"])
    species = {s.name: s for s in full.species}
    result.species.update(species[name] for name in spec["components"])
    result.add_phase(plan.target.phase, deepcopy(phase.model_hints), plan.site_ratios)
    result.add_phase_constituents(plan.target.phase, plan.target.constituent_array)
    # Preserve even missing SER as an explicit refusal: never accept an implicit
    # SGTE fallback as the full assessment's reference convention.
    for name in spec["components"]:
        if name == "VA" and name not in full.refstates:
            continue
        if name not in full.refstates:
            raise ValueError(f"Full database SER metadata for {name} is required.")
        result.refstates[name] = deepcopy(full.refstates[name])
    for record in full._parameters.all():
        if _target_record(record, plan.target):
            if record["parameter_type"] not in {
                *plan.parameter_types, *plan.absent_parameter_types,
            }:
                raise ValueError("Undeclared target contribution needs a producer.")
            result._parameters.insert(deepcopy(dict(record)))
    return result


def _evaluate(dbf, plan, spec):
    from libreCalphad.fitting.thermochemical import evaluate_unary_rows
    from libreCalphad.databases.endmember_implementation import _copy_database

    # Reduce ONLY the evaluation copy to the chosen unary configuration. The
    # stored full database phase, interactions, and species remain intact.
    reduced = _copy_database(dbf)
    phase = reduced.phases[plan.target.phase]
    species = {s.name: s for s in reduced.species}
    phase.constituents = tuple(frozenset([species[row[0]]])
                               for row in plan.target.constituent_array)
    rows = [{"output": output, "temperature": t, "pressure": spec["pressure"],
             "observed": 0.0, "reference_temperature": None,
             "source": "implementation_grid", "reference": "not experimental"}
            for output in ("CPM", "GM", "HM", "SM") for t in spec["grid"]]
    return evaluate_unary_rows(reduced, rows, phase=plan.target.phase,
                               components=spec["components"])


def _differences(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("Nonempty aligned comparison rows required.")
    result = {}
    for a, b in zip(left, right):
        if any(a[k] != b[k] for k in ("output", "temperature", "pressure")):
            raise ValueError("Comparison grids are not aligned.")
        delta = abs(a["predicted"] - b["predicted"])
        if not math.isfinite(delta):
            raise ValueError("Nonfinite implementation comparison.")
        result[a["output"]] = max(result.get(a["output"], 0), delta)
    return result


def run_unary_trial_implementation(
    trial_directory: str | Path, *, stage: str, seed_database: str | Path,
    registry_file: str | Path, output_directory: str | Path, review_reason: str,
    trusted_inputs: bool = False, acknowledge_nonconverged: bool = False,
    acknowledge_shared_symbols: bool = False, xml_relative_tolerance: float = 1e-8,
    preview_only: bool = False, context_datasets_directory: str | Path | None = None,
    context_configuration: dict | None = None,
) -> dict:
    """Regenerate one staged unary reference and save a full-database review copy.

    Output must be new with an existing parent. The trial, live registry, full
    seed, plugin, SER, and fitted coefficients are never updated. A complete
    manifest means evidence was saved, not scientific acceptance or promotion.
    preview_only labels hypothetical outputs without shared-effect acknowledgment.
    Optional context inputs add descriptive experimental/consumer comparisons only.
    """
    if trusted_inputs is not True:
        raise ValueError("Explicit trusted plugin/symbolic acknowledgment required.")
    if type(preview_only) is not bool:
        raise ValueError("preview_only must be boolean.")
    if preview_only and acknowledge_shared_symbols:
        raise ValueError("Preview does not acknowledge shared-symbol effects.")
    if (context_datasets_directory is None) != (context_configuration is None):
        raise ValueError("Supply context dataset directory and configuration together.")
    if context_configuration is not None:
        from libreCalphad.fitting.implementation_context import _configuration
        context_configuration = _configuration(context_configuration)
        if not Path(context_datasets_directory).is_dir():
            raise ValueError("Context dataset directory must exist.")
    from libreCalphad.databases.endmember_runtime_audit import (
        _effective_relative_tolerance,
    )
    tolerance = _effective_relative_tolerance("representation_normalized",
                                             xml_relative_tolerance)
    plan, models, spec, trial, raw, manifest_bytes = _trial_inputs(
        trial_directory, stage, review_reason, acknowledge_nonconverged,
    )
    output = Path(output_directory)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Implementation output must be new with an existing parent.")
    if output.resolve().is_relative_to(Path(trial_directory).resolve()):
        raise ValueError("Implementation outputs cannot be inside the source trial.")
    if context_datasets_directory is not None and output.resolve().is_relative_to(
        Path(context_datasets_directory).resolve()
    ):
        raise ValueError("Implementation outputs cannot be inside context datasets.")
    inputs = {"full-seed.xml": Path(seed_database),
              "LCRefstates.json": Path(registry_file)}
    source_bytes = {name: path.read_bytes() for name, path in inputs.items()}
    registry = json.loads(source_bytes["LCRefstates.json"])
    if not isinstance(registry, dict):
        raise ValueError("The supplied registry must be an object.")
    from pycalphad import Database
    from libreCalphad.fitting.unary_trial import _stage
    from libreCalphad.fitting.persistence import _software_versions
    from libreCalphad.databases._implementation_report import save_implementation_report

    # Load precisely the bytes recorded above, not a concurrently edited input.
    full = Database.from_string(
        source_bytes["full-seed.xml"].decode("utf-8"), fmt="xml",
    )
    isolated = _isolated_seed(full, plan, spec)
    output.mkdir()
    marker = output / ".incomplete"
    marker.write_text("Incomplete, unapproved endmember implementation.\n")
    saved = output / "inputs"
    saved.mkdir()
    for name, data in source_bytes.items():
        (saved / name).write_bytes(data)
    # This is a generated isolation seed, not a replacement for the full input.
    write_xml_atomic(saved / "seed.xml", isolated)
    (saved / "trial-manifest.json").write_bytes(manifest_bytes)
    for name, data in raw.items():
        if name in ("candidate.json", "trial.json", "offset-fit.json",
                    "Cp-comparison.json"):
            (saved / name).write_bytes(data)
    (saved / "source-models.json").write_bytes(raw["inputs/source-models.json"])
    original_stage = saved / "selected-stage"
    original_stage.mkdir()
    for name in ("evaluation.json", "specification.json", "models.json"):
        (original_stage / name).write_bytes(raw[f"{stage}/{name}"])
    write_json_atomic(output / "plan.json", plan.to_dict(), indent=2, allow_nan=False)
    write_json_atomic(output / "observations.json", [], allow_nan=False)
    generated_evaluation = _stage(
        output / "generation", models, registry,
        raw[f"{stage}/plugin/LCSERparams.json"],
        raw[f"{stage}/plugin/refstate.py"], spec,
    )
    generated = Database(output / "generation/database.xml")
    generated_registry = json.loads(
        (output / "generation/plugin/LCRefstates.json").read_bytes()
    )
    impact = inspect_endmember_symbol_impact(full, generated, plan=plan)
    write_json_atomic(output / "symbol-impact.json", impact, indent=2, allow_nan=False)
    arguments = {"plan": plan, "registry": registry,
                 "generated_registry": generated_registry}
    if preview_only:
        implemented, updated_registry, evidence = preview_endmember_implementation(
            full, generated, **arguments,
        )
    else:
        implemented, updated_registry, evidence = apply_endmember_implementation(
            full, generated, **arguments,
            acknowledge_shared_symbols=acknowledge_shared_symbols,
        )
    seed_grid = _evaluate(full, plan, spec)
    before_xml = _evaluate(implemented, plan, spec)
    database_name = "preview.xml" if preview_only else "database.xml"
    registry_name = "registry-preview.json" if preview_only else "LCRefstates.json"
    write_xml_atomic(output / database_name, implemented)
    write_json_atomic(output / registry_name, updated_registry, indent=2)
    reloaded = Database(output / database_name)
    structure = verify_implementation_roundtrip(implemented, reloaded,
                                               relative_tolerance=tolerance)
    after_xml = _evaluate(reloaded, plan, spec)
    original_grid = _json(raw[f"{stage}/evaluation.json"])["grid"]
    new_grid = generated_evaluation["grid"]
    cp_reference = _json(raw["Cp-comparison.json"])
    full_cp = [r for r in after_xml if r["output"] == "CPM"]
    if [r["temperature"] for r in full_cp] != [r["temperature"] for r in cp_reference]:
        raise ValueError("Saved fitted-Cp comparison grid does not match the stage.")
    cp_comparison = [{"temperature": row["temperature"],
                      "saved_fitted_Cp": reference["fitted_Cp"],
                      "full_database_Cp": row["predicted"],
                      "difference": row["predicted"] - reference["fitted_Cp"]}
                     for row, reference in zip(full_cp, cp_reference)]
    write_json_atomic(output / "Cp-comparison.json", cp_comparison,
                      indent=2, allow_nan=False)
    context, context_data = None, None
    if context_configuration is not None:
        from libreCalphad.fitting.implementation_context import (
            evaluate_endmember_review_context, load_endmember_review_data,
        )
        context_data = load_endmember_review_data(
            context_datasets_directory, target=plan.target, symbol_impact=impact,
            configuration=context_configuration,
        )
        context = evaluate_endmember_review_context(
            full, reloaded, data=context_data,
            grid=spec["grid"], pressure=spec["pressure"],
        )
        evidence["not_checked"] = [
            "scientific acceptance", "general alloy/interphase behavior",
            "consumer effects beyond explicitly mapped endpoints/grid",
            "unmapped/unsupported dataset comparisons",
            "independent reference/normalization convention verification",
        ]
        write_json_atomic(output / "context-review.json", context,
                          indent=2, allow_nan=False)
        for entry in context_data["inventory"]:
            if entry.get("in_context"):
                path = saved / "context-datasets" / entry["source"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(context_data["source_snapshots"][entry["source"]])
    evidence.update({
        "schema_version": "1.0", "stage": stage,
        "candidate_outcome": trial["candidate_outcome"],
        "acknowledge_nonconverged": acknowledge_nonconverged is True,
        "output_database": database_name, "output_registry": registry_name,
        "context_review": {
            "status": context["coverage"]["status"] if context else "not_checked",
            "scope_phases": context["scope_phases"] if context else [],
            "observation_count": len(context["observations"]) if context else 0,
            "unmapped_phases": context["unmapped_phases"] if context else [],
        },
        "generation": generated_evaluation["generation"],
        "full_database_XML_preservation": structure,
        "comparison_basis": "pycalphad per mole atoms; no conversion",
        "max_absolute_difference_by_output": {
            "saved_stage_vs_regenerated": _differences(original_grid, new_grid),
            "regenerated_vs_full": _differences(new_grid, before_xml),
            "full_XML_roundtrip": _differences(before_xml, after_xml),
            "seed_vs_implemented": _differences(seed_grid, after_xml),
        },
        "source_Cp_export_max_difference": trial["max_absolute_Cp_export_difference"],
        "full_Cp_vs_saved_fit_max_difference": max(abs(r["difference"])
                                                  for r in cp_comparison),
        "source_not_checked": trial["not_checked"],
        "source_manifest_sha256": _hash(manifest_bytes),
        "input_hashes": {name: _hash(data) for name, data in source_bytes.items()},
        "implementation_hashes": {
            path.name: _hash(path.read_bytes()) for path in (
                Path(__file__),
                Path(__file__).parents[1] / "databases/endmember_implementation.py",
                Path(__file__).with_name("_unary_trial_worker.py"),
                Path(__file__).with_name("unary_trial.py"),
                Path(__file__).parents[1] / "models/energy.py",
                Path(__file__).parents[1] / "databases/db_utils.py",
                Path(__file__).parents[1] / "databases/_implementation_report.py",
                Path(__file__).with_name("implementation_context.py"),
            )
        },
    })
    rows = {"full_seed": seed_grid, "saved_stage": original_grid,
            "regenerated": new_grid,
            "full_before_XML": before_xml, "full_after_XML": after_xml}
    write_json_atomic(output / "evaluation.json", rows, indent=2, allow_nan=False)
    write_json_atomic(output / "implementation.json", evidence,
                      indent=2, allow_nan=False)
    save_implementation_report(output, evidence, rows, context)
    # Reverify all source evidence before completing, including files not used in
    # generation. Partial outputs survive concurrent source edits or failures.
    _, _, _, _, final_raw, final_manifest = _trial_inputs(
        trial_directory, stage, review_reason, acknowledge_nonconverged,
    )
    if final_manifest != manifest_bytes or final_raw != raw or any(
        path.read_bytes() != source_bytes[name] for name, path in inputs.items()
    ):
        raise RuntimeError("An input changed during implementation; incomplete bundle.")
    if context_data is not None:
        final_context = load_endmember_review_data(
            context_datasets_directory, target=plan.target, symbol_impact=impact,
            configuration=context_configuration,
        )
        if final_context["source_snapshots"] != context_data["source_snapshots"]:
            raise RuntimeError("Context datasets changed during review; incomplete.")
    from importlib.metadata import version
    versions = {**_software_versions(), "espei": version("espei")}
    manifest = {
        "completion_status": "complete", "assessment_status": "unapproved",
        "mode": evidence["mode"],
        "software_versions": versions,
        "files": {path.relative_to(output).as_posix(): {
            "sha256": _hash(path.read_bytes())}
                  for path in sorted(output.rglob("*"))
                  if path.is_file() and path != marker},
    }
    write_json_atomic(output / "manifest.json", manifest, indent=2, allow_nan=False)
    marker.unlink()
    return evidence
