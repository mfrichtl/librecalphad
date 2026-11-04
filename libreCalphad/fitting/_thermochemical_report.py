"""Self-contained HTML presentation of supplied trial evidence; no evaluation."""

import base64
from html import escape
import json


PLOT_NAMES = ("CPM", "GM", "HM", "SM", "DH", "DS", "Cp_export_error")


def _text(value):
    return escape("unavailable" if value is None else str(value))


def _table(headers, rows):
    headings = "".join(f'<th scope="col">{_text(h)}</th>' for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_text(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return (f'<div class="table-scroll"><table><thead><tr>{headings}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def render_trial_report(report: dict, fit: dict | None, plots: dict[str, bytes]) -> str:
    """Render supplied summaries and seven PNGs without external resources.

    All dynamic text is escaped. Plot bytes are embedded as base64 data URLs so
    the HTML can be copied/opened alone, offline. No JavaScript or remote assets.
    Missing plot evidence raises rather than publishing a broken complete report.
    fit=None renders a baseline-only report without calibration tables or claims.
    """
    for name in PLOT_NAMES:
        if name not in plots or not isinstance(plots[name], bytes):
            raise ValueError(f"PNG plot bytes required for {name}.")
        if not plots[name].startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG plot signature for {name}.")
    title = ("Unapproved nonstable unary baseline" if fit is None else
             "Unapproved unary thermochemical trial")
    text = [
        "<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta http-equiv="Content-Security-Policy" '
        'content="default-src &#39;none&#39;; img-src data:; '
        'style-src &#39;unsafe-inline&#39;">',
        f"<title>{title}</title>",
        "<style>",
        "body { font-family: system-ui, sans-serif; line-height: 1.5; color: #17202a;",
        "  background: #f5f7fa; margin: 0; padding: 1.5rem; }",
        "main { max-width: 1500px; margin: auto; background: white; padding: 2rem; }",
        "h1, h2 { line-height: 1.2; } h2 { margin-top: 2rem; }",
        ".notice { background: #fff3cd; border-left: 5px solid #997404;",
        "  padding: 1rem; }",
        "table { border-collapse: collapse; width: 100%; margin: 1rem 0; }",
        "th, td { border: 1px solid #ccd1d9; padding: .5rem; text-align: left; }",
        "th { background: #edf2f7; } .table-scroll { overflow-x: auto; }",
        "figure { margin: 1.5rem 0; } img { width: 100%; height: auto; }",
        "figcaption { font-weight: 600; } pre { white-space: pre-wrap;",
        "  overflow-wrap: anywhere; background: #f5f7fa; padding: 1rem; }",
        "p, li { overflow-wrap: anywhere; }",
        "@media print { body, main { background: white; padding: 0; }",
        "  figure { break-inside: avoid; } }",
        "</style></head><body><main>",
        f"<h1>{title}</h1>",
        '<p class="notice">No live files were changed. '
        "Trial completion is not acceptance.</p>",
        f"<p>Candidate: <strong>{_text(report['candidate_outcome'])}</strong>; "
        f"offsets: <strong>{_text(fit['status'] if fit else 'not fitted')}</strong>.</p>",
    ]
    for label, value in (
        ("Review reason", report["review_reason"]),
        ("Reference convention (declared)", report["reference_convention"]),
        ("Normalization (declared)", report["normalization_basis"]),
    ):
        text.append(f"<p><strong>{label}:</strong> {_text(value)}</p>")
    if fit is None:
        text += [
            "<h2>Baseline only</h2><p>No observations selected or offsets fitted. "
            "Native/export Cp parity and melting continuity remain unresolved; "
            "this baseline is not ready for calibration or implementation.</p>",
            f"<pre>{_text(json.dumps(report['offset_resets'], indent=2, allow_nan=False))}</pre>",
            "<h2>Scoped generation and preservation</h2>",
            f"<pre>{_text(json.dumps(report['baseline_generation'], indent=2, allow_nan=False))}</pre>",
        ]
    else:
        text += [
            "<h2>Joint offsets</h2>",
            _table(("Parameter", "Value", "Units"), (
                ("delta_H", fit["delta_H"], "J/mol"),
                ("delta_S", fit["delta_S"], "J/(mol K)"),
                ("Design rank", f"{fit['rank']}/2", "dimensionless"),
            )),
            "<p>Correction: <code>delta_G = delta_H - T*delta_S; delta_Cp = 0</code>.</p>",
            "<p>DH/DS are same-phase temperature increments; their offsets cancel. "
            "All supplied energy/entropy points are in-sample, not validation data.</p>",
            f"<p>Residual scales: {_text(report['scales'])}; "
            "equal point weights, not uncertainties.</p>",
            _table(("Output", "Points", "Sensitive", "RMSE before", "RMSE after"), (
                (output, summary["point_count"], summary["sensitive_point_count"],
                 (summary["before"] or {}).get("rmse"),
                 (summary["after"] or {}).get("rmse"))
                for output, summary in fit["by_output"].items()
            )),
        ]
    text += [
        "<h2>Export diagnostics</h2>",
        "<p>Max |database Cp - fitted Cp|: "
        f"{_text(report['max_absolute_Cp_export_difference'])} J/(mol K).</p>",
        "<p>No parity pass is inferred. Correction-transfer and XML round-trip "
        "differences are reported separately by output.</p>",
    ]
    diagnostics = {key: report[key] for key in (
        "correction_verification", "baseline_roundtrip_by_output",
        "corrected_roundtrip_by_output",
    )}
    formatted_diagnostics = json.dumps(diagnostics, indent=2, allow_nan=False)
    text.append(f"<pre>{_text(formatted_diagnostics)}</pre>")
    text += [
        ("<p>See <code>baseline.json</code> and the baseline " if fit is None else
         "<p>See <code>trial.json</code> and the baseline/corrected ") +
        "<code>evaluation.json</code> files for detailed SER metadata, "
        "phase hints, predictions, and generation evidence.</p>",
        "<h2>Not checked</h2><ul>",
        *(f"<li>{_text(value)}</li>" for value in report["not_checked"]),
        "</ul><h2>Plots</h2>",
    ]
    for name in PLOT_NAMES:
        label = "Cp export discrepancy" if name == "Cp_export_error" else name
        encoded = base64.b64encode(plots[name]).decode("ascii")
        text.append(
            f"<figure><figcaption>{label}</figcaption>"
            f'<img alt="{label}" src="data:image/png;base64,{encoded}"></figure>'
        )
    text.append("</main></body></html>")
    return "\n".join(text) + "\n"
