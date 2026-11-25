"""Disposable nonstable-unary LCRefState/native baseline generation only.

No offset fitting, live writes, or promotion. Trusted inputs execute in a fresh
worker; this is isolation from caches/plugins, not a sandbox for untrusted code.
"""

from copy import deepcopy
import hashlib
import math
import json
from pathlib import Path

from libreCalphad.atomic_io import write_json_atomic
from libreCalphad.fitting.candidate import (
    CandidateFit, FitObjective, OptimizerDiagnostics, _require_text,
)


def _target(target):
    if not isinstance(target, dict) or target.get("reference_role") != "nonstable":
        raise ValueError("Declare target.reference_role='nonstable' explicitly.")
    for key in ("element", "phase", "stable_phase", "stable_symbol",
                "phase_symbol", "registry_key"):
        _require_text(target.get(key), f"target.{key}")
    element, phase = target["element"], target["phase"]
    if (element == "VA" or phase == target["stable_phase"] or
        target["stable_symbol"] != "GHSER" + (element * 2)[:2] or
        target["phase_symbol"] != "G" + phase[:3].upper() + element or
        target["registry_key"] != f"{element}-{phase}"):
        raise ValueError("Explicit nonstable target references must follow ESPEI unary conventions.")
    configuration, ratios = target.get("configuration"), target.get("site_ratios")
    if (not isinstance(configuration, list) or not isinstance(ratios, list) or
        len(configuration) != len(ratios) or configuration.count(element) != 1 or
        any(name not in (element, "VA") for name in configuration) or
        not isinstance(target.get("components"), list) or
        set(target["components"]) != {element, "VA"} or
        len(target["components"]) != 2 or
        any(type(r) not in (int, float) or not math.isfinite(r) or r <= 0 for r in ratios) or
        ratios[configuration.index(element)] != 1):
        raise ValueError("Nonstable baseline requires explicit unary mapping and one atom per formula.")
    return deepcopy(target)


def run_nonstable_unary_baseline(config: dict, output_directory: str | Path) -> dict:
    """Generate a new unapproved baseline review, never fit or apply offsets.

    Requires a complete verified Cp candidate, its original model definitions,
    explicit nonstable/stable mappings, reset policy, trusted-input acknowledgment,
    review reason, basis/reference declarations, pressure, and positive grid.
    Melting continuity and fitted/native parity remain unresolved review evidence.
    """
    import numpy as np

    from libreCalphad.fitting.energy_baseline import prepare_fixed_energy_models
    from libreCalphad.fitting._thermochemical_report import PLOT_NAMES, render_trial_report
    from libreCalphad.fitting.persistence import _software_versions
    from libreCalphad.fitting.unary_trial import (
        _candidate, _export_models, _hash, _plots, _read_json,
        _require_candidate_target, _stage,
    )
    from libreCalphad.models import heat_capacity as hc

    config = deepcopy(config)
    if config.get("trusted_inputs") is not True:
        raise ValueError("Explicit trusted-input acknowledgment required.")
    for name in ("review_reason", "normalization_basis", "reference_convention"):
        _require_text(config.get(name), name)
    if type(config.get("reset_offsets")) is not bool:
        raise ValueError("Explicit boolean reset_offsets policy required.")
    target = _target(config.get("target"))
    grid, pressure = config.get("grid"), config.get("pressure")
    if (not isinstance(grid, list) or not grid or any(
        type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in grid
    )):
        raise ValueError("An explicit positive finite evaluation grid is required.")
    if type(pressure) not in (int, float) or not math.isfinite(pressure) or pressure <= 0:
        raise ValueError("Positive finite evaluation pressure required.")
    tolerance = config.get("xml_relative_tolerance", 1e-8)
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("XML relative tolerance must be finite and nonnegative.")
    directory = Path(output_directory)
    candidate_directory = Path(config["candidate_directory"])
    if directory.exists() or directory.is_symlink() or not directory.parent.is_dir():
        raise ValueError("Baseline directory must be new with an existing parent.")
    if directory.resolve().is_relative_to(candidate_directory.resolve()):
        raise ValueError("Baseline output cannot be within the Cp candidate.")
    inputs = {name: Path(config[name]) for name in (
        "models_file", "registry_file", "ser_file", "seed_database", "plugin_source",
    )}
    if any(not path.is_file() for path in inputs.values()):
        raise ValueError("Every explicitly supplied baseline input must be an existing file.")
    raw = {name: path.read_bytes() for name, path in inputs.items()}
    snapshot = _candidate(candidate_directory)
    candidate_hash = _hash(candidate_directory / "manifest.json")
    _require_candidate_target(snapshot, target)
    if config["normalization_basis"] != snapshot["provenance"].get("normalization_basis"):
        raise ValueError("Declared baseline basis must match the candidate basis; no conversion is applied.")
    objective = dict(snapshot["objective"])
    objective_value = objective.pop("value")
    candidate = CandidateFit(
        coefficients=snapshot["coefficients"], objective=FitObjective(**objective),
        objective_value=objective_value, predictions=snapshot["predictions"],
        optimizer=OptimizerDiagnostics(**snapshot["optimizer"]), provenance=snapshot["provenance"],
    )
    # Numeric infinite configuration bounds are permitted here, never decoded
    # from the strict-JSON provenance tags in the candidate snapshot.
    source_models = json.loads(raw["models_file"])[target["phase"]]
    export_window = config.get("default_symbolic_export_window")
    missing_windows = {
        key for key, model in source_models.items()
        if key.startswith("symbolic") and "temp_bounds" not in model
    }
    if export_window is not None and (
        not isinstance(export_window, list)
        or any(type(value) not in (int, float) for value in export_window)
        or export_window != [0, 10000] or not missing_windows
    ):
        raise ValueError("Declare [0, 10000] only for omitted symbolic bounds.")
    _export_models(snapshot, source_models, allow_two_state=True,
                   default_symbolic_export_window=export_window)
    prepared = prepare_fixed_energy_models(
        candidate, source_models, reset_offsets=config["reset_offsets"],
        acknowledge_nonconverged=config.get("acknowledge_nonconverged", False),
    )
    models = prepared["models"]
    stage_models = deepcopy(models)
    if export_window is not None:
        for key in missing_windows:
            stage_models[key]["temp_bounds"] = list(export_window)
    registry = json.loads(raw["registry_file"])
    element = target["element"]
    if (not isinstance(registry, dict) or not isinstance(registry.get(element), dict) or
        registry.get(f'{element}-{target["stable_phase"]}') != target["stable_symbol"] or
        not isinstance(_read_json(inputs["ser_file"]), dict)):
        raise ValueError("Require existing stable element models/alias and SER object; no mapping is inferred.")
    # Recheck named returned predictions on every saved objective row, including
    # legacy synthetic/zero rows. This is consistency, not physical validation.
    evidence = snapshot["provenance"].get("evaluation", {})
    if evidence.get("status") != "evaluated":
        raise ValueError("Evaluated Cp adapter row evidence is required.")
    saved_t = np.asarray(evidence["temperature"], dtype=float)
    observed = np.asarray(evidence["observed_Cp"], dtype=float)
    saved_cp = np.asarray(snapshot["predictions"], dtype=float)
    if (saved_t.shape != saved_cp.shape or observed.shape != saved_cp.shape or
        not np.all(np.isfinite(saved_t))):
        raise ValueError("Saved Cp evidence must have aligned finite temperatures.")
    reconstructed = hc._evaluate_heat_capacity([], {
        "models": models, "temperature_array": saved_t, "Cp_array": observed,
    })
    if not np.allclose(reconstructed, saved_cp, rtol=1e-12, atol=0):
        raise ValueError("Named prepared Cp predictions differ from the saved candidate.")
    spec = {**target, "baseline_only": True, "grid": sorted(set(grid)), "pressure": pressure,
            "xml_relative_tolerance": tolerance, **{name: config[name] for name in (
                "normalization_basis", "reference_convention", "review_reason",
            )}}
    directory.mkdir()
    marker = directory / ".incomplete"
    marker.write_text("Incomplete/unapproved nonstable baseline; no offset fitting.\n")
    saved_inputs = directory / "inputs"
    saved_inputs.mkdir()
    names = {"models_file": "source-models.json", "registry_file": "LCRefstates.json",
             "ser_file": "LCSERparams.json", "seed_database": "seed.xml",
             "plugin_source": "refstate.py"}
    for name, value in raw.items():
        (saved_inputs / names[name]).write_bytes(value)
    write_json_atomic(directory / "candidate.json", snapshot, indent=2, allow_nan=False)
    write_json_atomic(directory / "observations.json", [], allow_nan=False)
    before = _stage(directory / "baseline", stage_models, registry, raw["ser_file"],
                    raw["plugin_source"], spec)
    cp_grid = [row for row in before["grid"] if row["output"] == "CPM"]
    temperatures = np.array([row["temperature"] for row in cp_grid])
    fitted_cp = hc._evaluate_heat_capacity([], {
        "models": models, "temperature_array": temperatures, "Cp_array": np.ones(len(temperatures)),
    }).tolist()
    if not all(math.isfinite(value) for value in fitted_cp):
        raise ValueError("Candidate Cp grid evaluation is nonfinite; baseline left incomplete.")
    comparisons = [{"temperature": row["temperature"], "fitted_Cp": value,
                    "database_Cp": row["predicted"], "difference": row["predicted"] - value}
                   for row, value in zip(cp_grid, fitted_cp)]
    write_json_atomic(directory / "Cp-comparison.json", comparisons, indent=2, allow_nan=False)
    report = {
        "schema_version": "1.0", "mode": "nonstable_baseline_only",
        "assessment_status": "unapproved", "offset_status": "not_fitted",
        "ready_for_calibration": False, "candidate_outcome": candidate.outcome,
        "candidate_manifest_sha256": candidate_hash, "target": target,
        "acknowledge_nonconverged": config.get("acknowledge_nonconverged", False),
        "reset_offsets": config["reset_offsets"], "offset_resets": prepared["offset_resets"],
        **({"default_symbolic_export_windows": {
            key: list(export_window) for key in sorted(missing_windows)
        }} if export_window is not None else {}),
        **{name: config[name] for name in ("normalization_basis", "reference_convention", "review_reason")},
        "source_hashes": {name: hashlib.sha256(value).hexdigest() for name, value in raw.items()},
        "implementation_hashes": {path.relative_to(Path(__file__).parents[1]).as_posix(): _hash(path)
                                  for path in (
            Path(__file__), Path(__file__).with_name("unary_trial.py"),
            Path(__file__).with_name("energy_baseline.py"),
            Path(__file__).with_name("candidate.py"), Path(__file__).with_name("heat_capacity.py"),
            Path(__file__).with_name("_unary_trial_worker.py"),
            Path(__file__).with_name("_thermochemical_report.py"),
            Path(__file__).with_name("thermochemical.py"), Path(hc.__file__),
            Path(hc.__file__).with_name("energy.py"), Path(hc.__file__).with_name("_twostate.py"),
            Path(__file__).parents[1] / "databases/db_utils.py",
            Path(__file__).parents[1] / "databases/endmember_implementation.py",
            Path(__file__).parents[1] / "databases/endmember_audit.py",
            Path(__file__).parents[1] / "databases/endmember_runtime_audit.py",
        )},
        "saved_Cp_consistency": {"rows": len(saved_cp), "relative_tolerance": 1e-12,
                                 "absolute_tolerance": 0,
                                 "max_absolute_difference": float(np.max(abs(reconstructed-saved_cp)))},
        "native_two_state_policy": "GD_only_not_also_registry_Gibbs",
        "baseline_generation": before["generation"],
        "registry_preservation": {"selected_key": target["registry_key"],
                                  "unselected_keys_preserved": True, "SER_bytes_preserved": True},
        "database_basis": "pycalphad per mole atoms; no measurement-basis conversion applied",
        "baseline_roundtrip_by_output": before["roundtrip"]["by_output"],
        "corrected_roundtrip_by_output": None, "correction_verification": None,
        "max_absolute_Cp_export_difference": max(abs(r["difference"]) for r in comparisons),
        "not_checked": ["melting continuity", "fitted/native Cp parity accepted",
                        "measurement/database normalization compatibility independently verified",
                        "H/S reference convention independently verified", "SER convention agreement",
                        "observation selection and offset calibration", "assessment acceptance",
                        "alloy/interphase behavior", "shared-symbol consumers' thermodynamic changes"],
    }
    _plots(directory, before, None, fitted_cp, baseline_only=True)
    (directory / "report.html").write_text(render_trial_report(
        report, None, {name: (directory / "plots" / f"{name}.png").read_bytes() for name in PLOT_NAMES},
    ), encoding="utf-8")
    write_json_atomic(directory / "baseline.json", report, indent=2, allow_nan=False)
    if (any(path.read_bytes() != raw[name] or
            (saved_inputs / names[name]).read_bytes() != raw[name]
            for name, path in inputs.items()) or
        _candidate(candidate_directory) != snapshot or
        _hash(candidate_directory / "manifest.json") != candidate_hash):
        raise RuntimeError("A source changed during baseline generation; evidence left incomplete.")
    manifest = {
        "completion_status": "complete", "assessment_status": "unapproved",
        "bundle_role": "nonstable_unary_baseline_not_offset_fit_or_implementation",
        "software_versions": _software_versions(),
        "files": {path.relative_to(directory).as_posix(): {"sha256": _hash(path)}
                  for path in sorted(directory.rglob("*")) if path.is_file() and path != marker},
    }
    write_json_atomic(directory / "manifest.json", manifest, indent=2, allow_nan=False)
    marker.unlink()
    return report
