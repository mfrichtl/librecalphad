"""Explicit new-directory candidate bundles with a last-written completion manifest."""

import base64
import csv
import hashlib
import html
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

from libreCalphad.atomic_io import write_json_atomic
from libreCalphad.fitting.candidate import CandidateFit, FitObjective, OptimizerDiagnostics
from libreCalphad.fitting.diagnostics import (
    DEFAULT_TEMPERATURE_BREAKS,
    build_fit_diagnostics,
)


def fitting_software_versions():
    """Record versions of the fitting tools and numerical libraries, if installed."""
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


def load_candidate_snapshot(directory: str | Path) -> dict:
    """Read a complete, hash-verified, numerically valid candidate snapshot.

    Older Markdown-only bundles are supported. This does not approve a fit or
    require optimizer convergence; consumers must check its outcome themselves.
    """
    def read_json(path):
        def reject(value):
            raise ValueError(f"Nonfinite JSON literal {value!r} is unsupported here.")
        return json.loads(path.read_bytes(), parse_constant=reject)

    directory = Path(directory).resolve()
    if (directory / ".incomplete").exists():
        raise ValueError("Candidate bundle is incomplete.")
    manifest = read_json(directory / "manifest.json")
    required = {"candidate.json", "diagnostics.json", "provenance.json",
                "residuals.csv", "report.md", "plots/cp_fit.png",
                "plots/residuals.png", "plots/parity.png"}
    if (manifest.get("completion_status") != "complete" or
        not required.issubset(manifest.get("files", {}))):
        raise ValueError("A complete candidate review bundle is required.")
    for name, evidence in manifest["files"].items():
        path = directory / name
        if (not path.resolve().is_relative_to(directory) or path.is_symlink() or
            not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != evidence.get("sha256")):
            raise ValueError(f"Candidate bundle hash/path verification failed: {name}")
    snapshot = read_json(directory / "candidate.json")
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


def _display(value):
    if value is None:
        return "unavailable"
    if isinstance(value, dict):
        return value.get("value", "unavailable")
    return f"{value:.6g}" if isinstance(value, (int, float)) else str(value)


def _report(diagnostics, model_equations=None):
    lines = [
        "# Unapproved candidate-fit report", "",
        f"Candidate outcome: **{diagnostics['outcome']}**.",
        f"Numerically valid: **{diagnostics['numerically_valid']}**.",
        "Bundle completion is not convergence, acceptance, or export approval.",
        "", f"Normalization declaration: {diagnostics['normalization_basis']}",
    ]
    if model_equations is not None:
        lines += ["", "## Model equations", "",
                  *("    " + line if line else "" for line in model_equations.splitlines())]
    lines += [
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


def _report_html(diagnostics: dict, plot_bytes: dict[str, bytes], model_equations=None) -> str:
    """Render supplied diagnostics and PNGs only; no model evaluation or I/O."""
    def show(value):
        return html.escape(str(_display(value)))

    def table(headings, rows):
        return (
            '<div class="table"><table><thead><tr>'
            + "".join(f"<th>{show(value)}</th>" for value in headings)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join(f"<td>{show(value)}</td>" for value in row) + "</tr>"
                for row in rows
            )
            + "</tbody></table></div>"
        )

    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>Unapproved candidate-fit report</title><style>',
        'body{font:15px system-ui,sans-serif;max-width:1300px;margin:2rem auto;'
        'padding:1rem;color:#24323b}table{border-collapse:collapse;width:100%;'
        'margin:1rem 0}td,th{border:1px solid #ccd3d8;padding:6px;text-align:left;'
        'overflow-wrap:anywhere}.table{overflow-x:auto}img{max-width:100%;height:auto}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere}.notice{background:#fff0c8;'
        'padding:1rem}h2{margin-top:2rem}',
        '</style></head><body><h1>Unapproved candidate-fit report</h1>',
        '<p class="notice">Bundle completion is not convergence, acceptance, or '
        'export approval. In-sample descriptive evidence only.</p>',
        f'<p>Candidate outcome: <strong>{show(diagnostics["outcome"])}</strong>.</p>',
        '<p>Numerically valid: ' + html.escape(str(diagnostics["numerically_valid"])) + '.</p>',
        f'<p>Normalization declaration: {show(diagnostics["normalization_basis"])}</p>',
    ]
    if model_equations is not None:
        parts.append("<h2>Model equations</h2><pre>" + html.escape(model_equations) + "</pre>")
    parts += [
        '<h2>Optimizer</h2><pre>'
        + html.escape(json.dumps(diagnostics["optimizer"], indent=2, allow_nan=False))
        + '</pre>',
        f'<p>Reported objective: {show(diagnostics["objective"]["value"])}<br>'
        'Recomputed objective from supplied rows: '
        f'{show(diagnostics["objective_comparison"]["diagnostic_recomputed"])}</p>',
        '<h2>Goodness of fit (unweighted, in-sample)</h2>',
        '<p>Errors are predicted minus observed. Relative statistics exclude zeros. '
        'Missing/nonfinite residuals are excluded from metrics; inspect counts. '
        'Synthetic targets are not measurements.</p>',
        table(
            ["Scope", "Status", "Points", "Usable errors", "Bias", "MAE", "RMSE",
             "Relative RMSE", "Zero violations"],
            ([scope, summary["status"], summary["point_count"],
              summary["absolute_error_count"],
              (summary["absolute"] or {}).get("bias"),
              (summary["absolute"] or {}).get("mae"),
              (summary["absolute"] or {}).get("rmse"),
              (summary["relative"] or {}).get("rmse"), summary["zero_violation_count"]]
             for scope, summary in diagnostics["scopes"].items()),
        ),
        '<h2>Per-reference experimental residuals</h2>',
        table(
            ["Reference", "Points", "Relative RMSE", "Experimental objective fraction"],
            ([row["reference"] or "Unknown reference", row["point_count"],
              (row["relative"] or {}).get("rmse"), row["experimental_objective_fraction"]]
             for row in diagnostics["by_reference"]),
        ),
        '<h2>Temperature-range experimental residuals</h2>',
        '<p>Lower bounds are inclusive; upper bounds are exclusive. '
        'None denotes an unbounded endpoint.</p>',
        table(
            ["Lower bound (K)", "Upper bound (K)", "Points", "Relative RMSE",
             "Experimental objective fraction"],
            ([str(row["lower_inclusive"]), str(row["upper_exclusive"]),
              row["experimental"]["point_count"],
              (row["experimental"]["relative"] or {}).get("rmse"),
              row["experimental"]["experimental_objective_fraction"]]
             for row in diagnostics["by_temperature"]),
        ),
        '<h2>Parameter review</h2>',
        '<p>Only explicit configured bounds are checked; defaults are not inferred.</p>',
        table(
            ["Model", "Coefficient", "Value", "Requested mode", "Effective mode",
             "Explicit-bound status"],
            ([row["model"], row["parameter"], row["value"], row["requested_mode"],
              row["effective_mode"], row["bound_status"]]
             for row in diagnostics["parameters"]),
        ),
        '<h2>Review notes</h2><ul>'
        + "".join(f"<li>{show(warning)}</li>" for warning in diagnostics["warnings"])
        + '</ul><h2>Plots</h2>',
    ]
    for name, caption in (
        ("plots/cp_fit.png", "Cp fit and low-temperature detail"),
        ("plots/residuals.png", "Absolute and relative residuals"),
        ("plots/parity.png", "Parity"),
    ):
        encoded = base64.b64encode(plot_bytes[name]).decode("ascii")
        parts.append(
            f'<figure><img alt="{html.escape(caption)}" '
            f'src="data:image/png;base64,{encoded}">'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>'
        )
    parts += [
        '<p>Lines join objective-row predictions, not a dense validation grid. '
        'No uncertainties, independent validation, or model-selection scores are '
        'inferred. The bundle retains candidate.json, diagnostics.json, provenance.json, '
        'residuals.csv, and standalone plot files as evidence.</p>',
        '</body></html>',
    ]
    return "\n".join(parts)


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
    prediction_breaks: tuple[float, ...] = (),
    model_equations: str | None = None,
) -> Path:
    """Save a candidate, diagnostics, Markdown/standalone HTML, and plots.

    The parent must exist. An exclusive mkdir refuses existing directories, files,
    and symlinks. Failures retain a .incomplete marker and any written evidence;
    never delete or overwrite a failed run to retry. A complete bundle requires
    manifest.json AND absence of .incomplete. This is not assessment promotion.
    Supply prediction_breaks for known discontinuities; exact boundary rows
    belong to the lower branch. Breaks do not affect metrics or optimization.
    Supply model_equations as plain text to include the assessment's equations
    and their conventions in both reports. It does not change the candidate.
    """
    if model_equations is not None and (
        not isinstance(model_equations, str) or not model_equations.strip()
    ):
        raise ValueError("model_equations must be nonempty plain text or None.")
    diagnostics = build_fit_diagnostics(
        candidate, temperature_breaks=temperature_breaks,
        bound_proximity_fraction=bound_proximity_fraction,
        prediction_breaks=prediction_breaks,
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
    (directory / "report.md").write_text(_report(diagnostics, model_equations), encoding="utf-8")
    from libreCalphad.fitting.plots import render_fit_plots

    plots = render_fit_plots(diagnostics, directory / "plots")
    (directory / "report.html").write_text(
        _report_html(diagnostics, {name: (directory / name).read_bytes() for name in plots},
                     model_equations),
        encoding="utf-8",
    )
    names = [
        "candidate.json", "diagnostics.json", "provenance.json",
        "residuals.csv", "report.md", "report.html", *plots,
    ]
    manifest = {
        "schema_version": "1.0", "completion_status": "complete",
        "assessment_status": "unapproved", "candidate_outcome": candidate.outcome,
        "software_versions": fitting_software_versions(),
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
