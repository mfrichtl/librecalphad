"""Disposable stable-unary LCRefState export, offset calibration, and review.

This is explicit file orchestration, not part of candidate fitting or promotion.
The supplied plugin source and symbolic models must be trusted executable inputs.
"""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from libreCalphad.atomic_io import write_json_atomic


def _read_json(path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON literal {value!r} is unsupported here.")
    return json.loads(Path(path).read_bytes(), parse_constant=reject)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _candidate(directory):
    from libreCalphad.fitting.candidate import (
        CandidateFit, FitObjective, OptimizerDiagnostics,
    )
    directory = Path(directory).resolve()
    if (directory / ".incomplete").exists():
        raise ValueError("Candidate bundle is incomplete.")
    manifest = _read_json(directory / "manifest.json")
    required = {"candidate.json", "diagnostics.json", "provenance.json",
                "residuals.csv", "report.md", "plots/cp_fit.png",
                "plots/residuals.png", "plots/parity.png"}
    if (manifest.get("completion_status") != "complete" or
        not required.issubset(manifest.get("files", {}))):
        raise ValueError("A complete candidate review bundle is required.")
    for name, evidence in manifest["files"].items():
        path = directory / name
        if (not path.resolve().is_relative_to(directory) or path.is_symlink() or
            not path.is_file() or _hash(path) != evidence.get("sha256")):
            raise ValueError(f"Candidate bundle hash/path verification failed: {name}")
    snapshot = _read_json(directory / "candidate.json")
    objective = dict(snapshot["objective"])
    value = objective.pop("value")
    candidate = CandidateFit(
        coefficients=snapshot["coefficients"], objective=FitObjective(**objective),
        objective_value=value, optimizer=OptimizerDiagnostics(**snapshot["optimizer"]),
        predictions=snapshot["predictions"], provenance=snapshot["provenance"],
    )
    if (candidate.to_dict() != snapshot or not candidate.numerically_valid or
        manifest.get("candidate_outcome") != candidate.outcome):
        raise ValueError("Candidate snapshot is inconsistent or numerically invalid.")
    return snapshot


def _require_candidate_target(snapshot: dict, target: dict) -> None:
    """Check every explicit target declaration against the stable-unary request."""
    provenance = snapshot["provenance"]
    array = [[name] for name in target["configuration"]]
    declared = False
    for source in ("caller", "selection_record"):
        if source not in provenance:
            continue
        record = provenance[source]
        if not isinstance(record, dict):
            raise ValueError(f"Candidate provenance.{source} must be an object.")
        if "target" not in record:
            continue
        declared = True
        path = f"provenance.{source}.target"
        candidate_target = record["target"]
        if (not isinstance(candidate_target, dict)
            or candidate_target.get("phase") != target["phase"]
            or candidate_target.get("constituent_array") != array):
            raise ValueError(f"Candidate {path} must match the phase and ordered constituents.")
        if "site_ratios" in candidate_target:
            ratios = candidate_target["site_ratios"]
            if (not isinstance(ratios, list)
                or any(type(value) not in (int, float) for value in ratios)
                or ratios != target["site_ratios"]):
                raise ValueError(f"Candidate {path}.site_ratios must match the requested site ratios.")
    if not declared:
        raise ValueError(
            "Candidate must explicitly declare a target in provenance.caller.target "
            "or provenance.selection_record.target."
        )


def _export_models(snapshot, source_models, *, allow_two_state=False,
                   default_symbolic_export_window=None):
    from libreCalphad.fitting.heat_capacity import _model_snapshot, _named_coefficients

    if _model_snapshot(source_models) != snapshot["provenance"]["model_configuration"]:
        raise ValueError(
            "Selected model definitions do not match the candidate inputs."
        )
    # Check exact named coefficient coverage, not legacy instruction/cache layout.
    names = _named_coefficients(source_models)
    values = snapshot["coefficients"]
    if set(names) != set(values) or any(
        set(names[k]) != set(values[k]) for k in names
    ):
        raise ValueError("Candidate named coefficients do not cover model definitions.")
    result = {}
    for model, coefficients in values.items():
        if model not in ("einstein", "xiong", "melt", "offset") and not (
            model.startswith("symbolic")
        ) and not (allow_two_state and model == "two-state"):
            raise NotImplementedError(
                f"Trial export does not support {model!r}; no contribution was dropped."
            )
        result[model] = {name: [coefficients[name], "fix"]
                          for name in source_models[model] if name in coefficients}
        if model == "two-state":
            from libreCalphad.models._twostate import _bind_twostate_expression

            expression = source_models[model]["expression"]
            _bind_twostate_expression(expression, coefficients=coefficients)
            result[model]["expression"] = deepcopy(expression)
        if model.startswith("symbolic"):
            bounds = source_models[model].get("temp_bounds", default_symbolic_export_window)
            if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or
                any(type(value) not in (int, float) or math.isnan(value)
                    for value in bounds) or bounds[0] >= bounds[1]):
                raise ValueError("Symbolic bounds must be ordered numeric endpoints.")
            result[model].update(expression=deepcopy(source_models[model]["expression"]),
                                 temp_bounds=deepcopy(bounds))
    if "offset" in result and any(
        a in result["offset"] and b in result["offset"]
        for a, b in (("HM", "enthalpy"), ("SM", "entropy"))
    ):
        raise ValueError("Ambiguous duplicate offset aliases in candidate.")
    return result


def _stage(directory, models, registry, ser_bytes, plugin_bytes, spec):
    directory.mkdir()
    plugin = directory / "plugin"
    plugin.mkdir()
    (plugin / "refstate.py").write_bytes(plugin_bytes)
    (plugin / "LCSERparams.json").write_bytes(ser_bytes)
    registry = deepcopy(registry)
    role = spec.get("reference_role", "stable")
    if role == "nonstable" and spec.get("baseline_only") is True:
        # The Gibbs difference belongs ONLY to native GD. Do not rely on a
        # particular plugin builder silently ignoring a two-state dictionary.
        residual = deepcopy(models)
        residual.pop("two-state", None)
        for name in ("HM_increment", "SM_increment"):
            residual.get("offset", {}).pop(name, None)
        registry[spec["registry_key"]] = residual
    elif role == "stable":
        registry[spec["element"]] = models
        registry[f'{spec["element"]}-{spec["phase"]}'] = spec["stable_symbol"]
    else:
        raise ValueError("Nonstable generation requires the baseline-only producer.")
    # Plugin model inputs retain numeric infinite temperature bounds. They are
    # not strict-JSON report evidence and must never be decoded from tags.
    write_json_atomic(plugin / "LCRefstates.json", registry, indent=2)
    # Disposable entry-point installation: no pip/install or changes to the
    # companion checkout. Discovery resolves the copied, hash-recorded source.
    metadata = plugin / "librecalphad_trial_refstates-0.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: librecalphad-trial-refstates\nVersion: 0.0\n"
    )
    (metadata / "entry_points.txt").write_text(
        "[espei.reference_states]\nLCRefState = refstate\n"
    )
    write_json_atomic(directory / "models.json", models, indent=2)
    write_json_atomic(directory / "specification.json", spec, indent=2, allow_nan=False)
    resources = ({path: _hash(path) for path in (
        plugin / "refstate.py", plugin / "LCRefstates.json", plugin / "LCSERparams.json",
        metadata / "METADATA", metadata / "entry_points.txt",
        directory / "models.json", directory / "specification.json",
    )} if role == "nonstable" else {})
    environment = {**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    package_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(
        [package_root, environment.get("PYTHONPATH", "")]
    )
    with (directory / "generation.log").open("x") as stream:
        process = subprocess.run(
            [sys.executable, "-B", "-m", "libreCalphad.fitting._unary_trial_worker",
             str(directory.resolve())], env=environment, stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if process.returncode:
        raise RuntimeError(
            "Trial generation failed; partial evidence retained in "
            f"{directory.name}/generation.log."
        )
    if any(_hash(path) != expected for path, expected in resources.items()):
        raise RuntimeError("Baseline generation resources changed; partial evidence retained.")
    return _read_json(directory / "evaluation.json")


def _plots(directory, before, after, fitted_cp, *, baseline_only=False):
    import matplotlib.pyplot as plt

    plots = directory / "plots"
    plots.mkdir()
    for output in ("CPM", "GM", "HM", "SM", "DH", "DS"):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        try:
            selected = [row for row in before["rows"] if row["output"] == output
                        and row["predicted"] is not None]
            corrected = [row for row in after["rows"] if row["output"] == output
                         and row["predicted"] is not None] if after else []
            for source in sorted({row["source"] for row in selected}):
                rows = sorted([r for r in selected if r["source"] == source],
                              key=lambda r: r["temperature"])
                ts = [r["temperature"] for r in rows]
                axes[0].scatter(ts, [r["observed"] for r in rows], s=10,
                                label=rows[0]["reference"])
                axes[1].scatter(ts, [r["predicted"] - r["observed"] for r in rows],
                                s=10, label=f'{rows[0]["reference"]}: before')
            if output in ("CPM", "GM", "HM", "SM"):
                for evaluation, label in ((before, "Generated baseline" if baseline_only else "Before correction"),
                                          (after, "After correction")):
                    if evaluation:
                        grid = [r for r in evaluation["grid"] if r["output"] == output]
                        axes[0].plot([r["temperature"] for r in grid],
                                     [r["predicted"] for r in grid], label=label)
                if output == "CPM":
                    grid = [r for r in before["grid"] if r["output"] == "CPM"]
                    axes[0].plot([r["temperature"] for r in grid], fitted_cp,
                                 "--", label="Saved Cp candidate")
            else:
                for selected_rows, label in ((selected, "Before"),
                                             (corrected, "After")):
                    rows = sorted(selected_rows, key=lambda r: r["temperature"])
                    axes[0].plot([r["temperature"] for r in rows],
                                 [r["predicted"] for r in rows], label=label)
            if corrected:
                axes[1].scatter([r["temperature"] for r in corrected],
                                [r["predicted"] - r["observed"] for r in corrected],
                                marker="x", s=12, label="After correction")
            for rows, label, marker in ((selected, "Before", "o"),
                                         (corrected, "After", "x")):
                if rows:
                    axes[2].scatter([r["observed"] for r in rows],
                                    [r["predicted"] for r in rows], s=12,
                                    marker=marker, label=label)
            if selected:
                values = [r[key] for r in selected + corrected
                          for key in ("observed", "predicted")]
                axes[2].plot([min(values), max(values)], [min(values), max(values)],
                             color="black", linewidth=0.5)
            if not selected:
                for ax in axes:
                    ax.text(0.5, 0.5, "No available observations", ha="center",
                            transform=ax.transAxes)
            units = "J/(mol K)" if output in ("CPM", "SM", "DS") else "J/mol"
            for ax in axes:
                ax.set_xlabel("Temperature (K)")
                ax.set_ylabel(f"{output} ({units}; declared supplied basis)")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=6)
            axes[1].axhline(0, color="black", linewidth=0.5)
            axes[1].set_title("Predicted − observed")
            axes[2].set_title("Parity")
            axes[2].set_xlabel(f"Observed {output} ({units})")
            axes[2].set_ylabel(f"Predicted {output} ({units})")
            fig.suptitle(f"Unapproved baseline: {output}; no observations selected" if baseline_only
                         else f"Unapproved trial: {output}; in-sample evidence")
            fig.tight_layout()
            fig.savefig(plots / f"{output}.png", dpi=140)
        finally:
            plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    try:
        grid = [r for r in before["grid"] if r["output"] == "CPM"]
        ax.plot([r["temperature"] for r in grid],
                [r["predicted"] - value for r, value in zip(grid, fitted_cp)])
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel("Database Cp − fitted Cp (J/(mol K))")
        ax.set_title("Export discrepancy, separate from experimental residuals")
        fig.tight_layout()
        fig.savefig(plots / "Cp_export_error.png", dpi=140)
    finally:
        plt.close(fig)


def run_unary_thermochemical_trial(config: dict, output_directory: str | Path) -> dict:
    """Generate baseline/corrected trial artifacts, never promote live files.

    Explicit inputs, target, scales, reference/basis declarations, trusted-input
    acknowledgment, and review reason are required. Acknowledging a non-converged
    candidate authorizes this trial only. No fitted Cp coefficient is optimized.
    """
    from libreCalphad.fitting._thermochemical_report import (
        PLOT_NAMES, render_trial_report,
    )
    from libreCalphad.fitting.offsets import fit_thermochemical_offsets
    from libreCalphad.fitting.persistence import _software_versions
    from libreCalphad.fitting.thermochemical import load_unary_thermochemical_data
    from libreCalphad.models import heat_capacity as hc
    import numpy as np

    config = deepcopy(config)
    for name in ("review_reason", "reference_convention", "normalization_basis"):
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError(f"Explicit {name} declaration required.")
    if config.get("trusted_inputs") is not True:
        raise ValueError("Explicit trusted-input acknowledgment required.")
    target = config["target"]
    if target.get("reference_role", "stable") != "stable":
        raise ValueError("Offset-calibrating trials support stable unary targets only.")
    element, phase = target["element"], target["phase"]
    expected_symbol = "GHSER" + (element * 2)[:2]
    if target["stable_symbol"] != expected_symbol:
        raise ValueError("Stable symbol must follow the ESPEI element convention.")
    if (len(target["site_ratios"]) != len(target["configuration"]) or
        any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            for value in target["site_ratios"])):
        raise ValueError("Explicit positive finite target site ratios required.")
    if (target["configuration"].count(element) != 1 or
        set(target["configuration"]) - {element, "VA"} or
        set(target["components"]) != {element, "VA"} or
        target["site_ratios"][target["configuration"].index(element)] != 1):
        raise ValueError("Initial trial supports one non-vacancy atom per formula.")
    pressure = config["pressure"]
    if (type(pressure) not in (int, float) or not math.isfinite(pressure)
        or pressure <= 0):
        raise ValueError("Evaluation grid pressure must be positive and finite.")
    directory = Path(output_directory)
    if directory.exists() or directory.is_symlink() or not directory.parent.is_dir():
        raise ValueError("Trial directory must be new with an existing parent.")
    if any(directory.resolve().is_relative_to(Path(config[key]).resolve())
           for key in ("candidate_directory", "datasets_directory")):
        raise ValueError("Trial outputs cannot be inside candidate or dataset inputs.")
    inputs = {name: Path(config[name]) for name in (
        "models_file", "registry_file", "ser_file", "seed_database", "plugin_source",
    )}
    for path in inputs.values():
        if not path.is_file():
            raise ValueError(f"Required trial input file is missing: {path.name}")
    raw_inputs = {name: path.read_bytes() for name, path in inputs.items()}
    snapshot = _candidate(config["candidate_directory"])
    candidate_manifest_hash = _hash(
        Path(config["candidate_directory"]) / "manifest.json"
    )
    _require_candidate_target(snapshot, target)
    if snapshot["outcome"] == "not_converged" and config.get(
        "acknowledge_nonconverged"
    ) is not True:
        raise ValueError(
            "Non-converged candidate requires explicit trial acknowledgment."
        )
    source_models = json.loads(raw_inputs["models_file"])[phase]
    models = _export_models(snapshot, source_models)
    selected = load_unary_thermochemical_data(
        config["datasets_directory"], phase=phase, components=target["components"],
        configuration=target["configuration"], site_ratios=target["site_ratios"],
        increment_reference_temperature=config["increment_reference_temperature"],
    )
    # Read everything before creating output. Preserve raw SER and plugin bytes.
    registry = json.loads(raw_inputs["registry_file"])
    if (not isinstance(registry, dict) or
        not isinstance(_read_json(inputs["ser_file"]), dict)):
        raise ValueError("Registry and SER inputs must be objects.")
    scales = config["scales"]
    for output in {row["output"] for row in selected["observations"]} - {"CPM"}:
        value = scales.get(output)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"A positive finite scale is required for {output}.")
    grid = config["grid"]
    if (not isinstance(grid, list) or not grid or any(
        type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in grid
    )):
        raise ValueError("An explicit positive finite evaluation grid is required.")
    spec = {**target, "grid": sorted(set(grid)), "pressure": config["pressure"],
            "reference_role": "stable", "baseline_only": False}
    directory.mkdir()
    marker = directory / ".incomplete"
    marker.write_text("Incomplete/unapproved thermochemical trial.\n")
    saved_inputs = directory / "inputs"
    saved_inputs.mkdir()
    names = {"models_file": "source-models.json", "registry_file": "LCRefstates.json",
             "ser_file": "LCSERparams.json", "seed_database": "seed.xml",
             "plugin_source": "refstate.py"}
    for name, raw in raw_inputs.items():
        (saved_inputs / names[name]).write_bytes(raw)
    write_json_atomic(directory / "candidate.json", snapshot, indent=2, allow_nan=False)
    write_json_atomic(directory / "observations.json", selected["observations"],
                      indent=2, allow_nan=False)
    write_json_atomic(directory / "dataset-inventory.json", selected["inventory"],
                      indent=2, allow_nan=False)
    before = _stage(directory / "baseline", models, registry, raw_inputs["ser_file"],
                    raw_inputs["plugin_source"], spec)
    calibration_rows = [row for row in before["rows"] if row["output"] != "CPM"
                        and row["predicted"] is not None]
    fit = fit_thermochemical_offsets(
        calibration_rows, scales=scales,
        reference_convention=config["reference_convention"],
        normalization_basis=config["normalization_basis"],
    )
    write_json_atomic(directory / "offset-fit.json", fit, indent=2, allow_nan=False)
    after = None
    if fit["status"] == "determined":
        corrected = deepcopy(models)
        offset = corrected.setdefault("offset", {})
        for name, alias, delta in (("HM", "enthalpy", fit["delta_H"]),
                                   ("SM", "entropy", fit["delta_S"])):
            key = alias if alias in offset else name
            offset[key] = [offset.get(key, [0])[0] + delta, "fix"]
        after = _stage(directory / "corrected", corrected, registry,
                       raw_inputs["ser_file"], raw_inputs["plugin_source"], spec)
    # Compare effective exported Cp with candidate predictions, not Cp fit caches.
    cp_grid = [r for r in before["grid"] if r["output"] == "CPM"]
    temps = np.array([r["temperature"] for r in cp_grid])
    fixed = deepcopy(models)
    fitted_cp = hc._evaluate_heat_capacity([], {
        "temperature_array": temps, "Cp_array": np.ones(len(temps)), "models": fixed,
    }).tolist()
    if not all(math.isfinite(value) for value in fitted_cp):
        raise ValueError("Candidate Cp grid evaluation is nonfinite.")
    comparisons = [{"temperature": r["temperature"], "fitted_Cp": value,
                    "database_Cp": r["predicted"],
                    "difference": r["predicted"] - value}
                   for r, value in zip(cp_grid, fitted_cp)]
    corrected_cp = [r for r in after["grid"] if r["output"] == "CPM"] if after else []
    cp_change = max((abs(a["predicted"] - b["predicted"])
                     for a, b in zip(cp_grid, corrected_cp)), default=None)
    verification = None
    if after:
        errors = {output: [] for output in ("CPM", "GM", "HM", "SM", "DH", "DS")}
        for a, b in zip(before["rows"] + before["grid"],
                        after["rows"] + after["grid"]):
            if a["predicted"] is None:
                continue
            change = {"HM": fit["delta_H"], "SM": fit["delta_S"],
                      "GM": fit["delta_H"] - a["temperature"] * fit["delta_S"],
                      "CPM": 0, "DH": 0, "DS": 0}[a["output"]]
            errors[a["output"]].append(
                abs((b["predicted"] - a["predicted"]) - change)
            )
        verification = {
            "max_absolute_affine_transfer_error_by_output": {
                output: max(values, default=None) for output, values in errors.items()
            }, "max_absolute_Cp_change": cp_change,
        }
    write_json_atomic(directory / "Cp-comparison.json", comparisons,
                      indent=2, allow_nan=False)
    report = {
        "schema_version": "1.0", "assessment_status": "unapproved",
        "candidate_outcome": snapshot["outcome"], "offset_status": fit["status"],
        "review_reason": config["review_reason"],
        "acknowledge_nonconverged": config.get("acknowledge_nonconverged", False),
        "target": target, "normalization_basis": config["normalization_basis"],
        "reference_convention": config["reference_convention"],
        "scales": scales, "increment_reference_temperature":
        config["increment_reference_temperature"],
        "source_hashes": {name: hashlib.sha256(raw).hexdigest()
                          for name, raw in raw_inputs.items()},
        "implementation_hashes": {
            path.relative_to(
                Path(__file__).resolve().parents[1]
            ).as_posix(): _hash(path)
            for path in (
                Path(__file__), Path(__file__).with_name("offsets.py"),
                Path(__file__).with_name("thermochemical.py"),
                Path(__file__).with_name("_unary_trial_worker.py"),
                Path(__file__).with_name("_thermochemical_report.py"),
                Path(hc.__file__), Path(hc.__file__).with_name("energy.py"),
                Path(__file__).resolve().parents[1] / "databases/db_utils.py",
            )
        },
        "candidate_manifest_sha256": candidate_manifest_hash,
        "offsets": {key: fit[key] for key in ("delta_H", "delta_S", "rank")},
        "max_absolute_Cp_export_difference": max(abs(r["difference"])
                                                  for r in comparisons),
        "correction_verification": verification,
        "unavailable_observation_count": sum(
            row["predicted"] is None for row in before["rows"]
        ),
        "baseline_generation": before["generation"],
        "baseline_roundtrip_by_output": before["roundtrip"]["by_output"],
        "corrected_roundtrip_by_output": after["roundtrip"]["by_output"]
        if after else None,
        "not_checked": ["H/S reference convention independently verified",
                        "SER convention agreement", "assessment acceptance",
                        "interphase differences and unselected phases",
                        "experimental statistical independence/uncertainty"],
        "limitations": fit["limitations"],
    }
    _plots(directory, before, after, fitted_cp)
    plot_bytes = {name: (directory / "plots" / f"{name}.png").read_bytes()
                  for name in PLOT_NAMES}
    (directory / "report.html").write_text(
        render_trial_report(report, fit, plot_bytes), encoding="utf-8",
    )
    write_json_atomic(directory / "trial.json", report, indent=2, allow_nan=False)
    for name, path in inputs.items():
        if path.read_bytes() != raw_inputs[name]:
            raise RuntimeError(
                "A source changed during the trial; evidence left incomplete."
            )
    if (_candidate(config["candidate_directory"]) != snapshot or
        _hash(Path(config["candidate_directory"]) / "manifest.json") !=
        candidate_manifest_hash):
        raise RuntimeError("Candidate changed during trial; evidence left incomplete.")
    manifest = {
        "completion_status": "complete", "assessment_status": "unapproved",
        "software_versions": _software_versions(),
        "files": {path.relative_to(directory).as_posix(): {"sha256": _hash(path)}
                  for path in sorted(directory.rglob("*"))
                  if path.is_file() and path != marker},
    }
    write_json_atomic(directory / "manifest.json", manifest, indent=2, allow_nan=False)
    marker.unlink()
    return report
