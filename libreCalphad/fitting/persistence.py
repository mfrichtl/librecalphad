"""Explicit new-directory candidate bundles with a last-written completion manifest."""

import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

from libreCalphad.atomic_io import write_json_atomic
from libreCalphad.fitting.candidate import CandidateFit
from libreCalphad.fitting.diagnostics import (
    DEFAULT_TEMPERATURE_BREAKS,
    build_fit_diagnostics,
)


def _software_versions():
    versions = {"python": platform.python_version()}
    for package in (
        "libreCalphad", "numpy", "scipy", "pandas", "sympy", "symengine",
        "matplotlib", "pycalphad",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _display(value):
    if value is None:
        return "unavailable"
    if isinstance(value, dict):
        return value.get("value", "unavailable")
    return f"{value:.6g}" if isinstance(value, (int, float)) else str(value)


def _report(diagnostics):
    lines = [
        "# Unapproved candidate-fit report", "",
        f"Candidate outcome: **{diagnostics['outcome']}**.",
        f"Numerically valid: **{diagnostics['numerically_valid']}**.",
        "Bundle completion is not convergence, acceptance, or export approval.",
        "", f"Normalization declaration: {diagnostics['normalization_basis']}",
        "", "## Optimizer", "",
        "```json", json.dumps(diagnostics["optimizer"], indent=2, allow_nan=False),
        "```",
        "", f"Reported objective: {_display(diagnostics['objective']['value'])}",
        "Recomputed objective from supplied rows: "
        f"{_display(diagnostics['objective_comparison']['diagnostic_recomputed'])}",
        "", "## Goodness of fit (unweighted, in-sample)", "",
        "Errors are predicted minus observed. Relative statistics exclude zeros.",
        "Missing/nonfinite residuals are excluded from metrics; inspect counts.",
        "", "| Scope | Points | Usable errors | Bias | MAE | RMSE | "
        "Relative RMSE | Zero violations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, summary in diagnostics["scopes"].items():
        absolute, relative = summary["absolute"] or {}, summary["relative"] or {}
        lines.append(
            f"| {scope} | {summary['point_count']} | "
            f"{summary['absolute_error_count']} | "
            f"{_display(absolute.get('bias'))} | {_display(absolute.get('mae'))} | "
            f"{_display(absolute.get('rmse'))} | {_display(relative.get('rmse'))} | "
            f"{summary['zero_violation_count']} |"
        )
    lines += ["", "## Per-reference experimental residuals", "",
              "See diagnostics.json for counts, metrics, and objective contributions.",
              ""]
    for row in diagnostics["by_reference"]:
        relative = row["relative"] or {}
        label = str(row["reference"] or "Unknown reference").replace("\n", " ")
        lines.append(f"- {label}: n={row['point_count']}, relative RMSE="
                     f"{_display(relative.get('rmse'))}, objective fraction="
                     f"{_display(row['experimental_objective_fraction'])}")
    lines += ["", "## Temperature-range experimental residuals", ""]
    for row in diagnostics["by_temperature"]:
        summary = row["experimental"]
        lines.append(
            f"- [{row['lower_inclusive']}, {row['upper_exclusive']}) K "
            f"(None = unbounded): n={summary['point_count']}, relative RMSE="
            f"{_display((summary['relative'] or {}).get('rmse'))}, objective fraction="
            f"{_display(summary['experimental_objective_fraction'])}"
        )
    lines += ["", "## Parameter review", "",
              "Only explicit configured bounds are checked; defaults are not inferred.",
              ""]
    for row in diagnostics["parameters"]:
        lines.append(
            f"- {row['model']}.{row['parameter']}: {_display(row['value'])}; "
            f"requested={row['requested_mode']}, effective={row['effective_mode']}; "
            f"bounds={row['bound_status']}"
        )
    lines += ["", "## Review notes", "", *(f"- {w}" for w in diagnostics["warnings"]),
              "", "## Plots", "",
              "![Cp fit and low-temperature detail](plots/cp_fit.png)", "",
              "![Absolute and relative residuals](plots/residuals.png)", "",
              "![Parity](plots/parity.png)", "",
              "Lines join objective-row predictions, not a dense validation grid.",
              "No uncertainties, independent validation, or model-selection scores",
              "are inferred. See candidate.json and provenance.json for evidence.", ""]
    return "\n".join(lines)


def _write_residuals(path, points):
    fields = [
        "index", "temperature", "reference", "synthetic", "observed", "predicted",
        "finite_pair", "residual", "relative_residual", "zero_constraint",
        "objective_contribution",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({
            key: json.dumps(value, allow_nan=False)
            if isinstance(value, dict) else value
            for key, value in point.items()
        } for point in points)


def save_candidate(
    candidate: CandidateFit,
    output_directory: str | Path,
    *,
    temperature_breaks: tuple[float, ...] = DEFAULT_TEMPERATURE_BREAKS,
    bound_proximity_fraction: float = 0.01,
) -> Path:
    """Save an unapproved candidate, diagnostics, and plots in a NEW directory.

    The parent must exist. An exclusive mkdir refuses existing directories, files,
    and symlinks. Failures retain a .incomplete marker and any written evidence;
    never delete or overwrite a failed run to retry. A complete bundle requires
    manifest.json AND absence of .incomplete. This is not assessment promotion.
    """
    diagnostics = build_fit_diagnostics(
        candidate, temperature_breaks=temperature_breaks,
        bound_proximity_fraction=bound_proximity_fraction,
    )
    snapshot = candidate.to_dict()
    # Validate snapshots before claiming a destination. Even invalid numerical fits
    # serialize strictly because nonfinite evidence is explicitly tagged.
    json.dumps(snapshot, allow_nan=False)
    json.dumps(diagnostics, allow_nan=False)
    directory = Path(output_directory)
    directory.mkdir(exist_ok=False)
    marker = directory / ".incomplete"
    marker.write_text("Incomplete candidate bundle; not complete or approved.\n",
                      encoding="utf-8")
    write_json_atomic(directory / "candidate.json", snapshot, indent=2, allow_nan=False)
    write_json_atomic(directory / "diagnostics.json", diagnostics,
                      indent=2, allow_nan=False)
    write_json_atomic(directory / "provenance.json", snapshot["provenance"],
                      indent=2, allow_nan=False)
    _write_residuals(directory / "residuals.csv", diagnostics["points"])
    (directory / "report.md").write_text(_report(diagnostics), encoding="utf-8")
    from libreCalphad.fitting.plots import render_fit_plots

    plots = render_fit_plots(diagnostics, directory / "plots")
    names = [
        "candidate.json", "diagnostics.json", "provenance.json",
        "residuals.csv", "report.md", *plots,
    ]
    manifest = {
        "schema_version": "1.0", "completion_status": "complete",
        "assessment_status": "unapproved", "candidate_outcome": candidate.outcome,
        "software_versions": _software_versions(),
        "files": {
            name: {
                "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest()
            }
            for name in names
        },
    }
    write_json_atomic(directory / "manifest.json", manifest, indent=2, allow_nan=False)
    marker.unlink()
    return directory
