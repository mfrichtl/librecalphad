"""Offline presentation of implementation evidence, without acceptance policy."""

import base64
from html import escape
import json


def save_implementation_report(directory, evidence, rows):
    import matplotlib.pyplot as plt

    plots = directory / "plots"
    plots.mkdir()
    figures = []
    for output in ("CPM", "GM", "HM", "SM"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        try:
            reference = [r for r in rows["saved_stage"] if r["output"] == output]
            for name, values in rows.items():
                selected = [r for r in values if r["output"] == output]
                ts = [r["temperature"] for r in selected]
                axes[0].plot(ts, [r["predicted"] for r in selected], label=name)
                axes[1].plot(ts, [r["predicted"] - ref["predicted"]
                                 for r, ref in zip(selected, reference)], label=name)
            units = "J/(mol K)" if output in ("CPM", "SM") else "J/mol"
            for ax in axes:
                ax.set_xlabel("Temperature (K)")
                ax.set_ylabel(f"{output} ({units}; pycalphad per mole atoms)")
                ax.legend(fontsize=7)
            axes[1].set_title("Difference from saved stage; not experimental error")
            fig.tight_layout()
            path = plots / f"{output}.png"
            fig.savefig(path, dpi=140)
        finally:
            plt.close(fig)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        figures.append(f'<figure><figcaption>{output}</figcaption>'
                       f'<img alt="{output}" src="data:image/png;base64,{encoded}">'
                       '</figure>')
    text = [
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta http-equiv="Content-Security-Policy" '
        'content="default-src &#39;none&#39;; img-src data:; '
        'style-src &#39;unsafe-inline&#39;">',
        '<title>Unapproved endmember implementation</title>',
        '<style>body {font-family:system-ui,sans-serif; margin:2rem;}',
        'img {width:100%;height:auto;} pre {white-space:pre-wrap;',
        'overflow-wrap:anywhere;} figure {margin:1rem 0;}</style></head><body>',
        '<h1>Unapproved endmember implementation</h1>',
        '<p>Full-database review copy only. No live inputs were changed. '
        'Completion and numerical transfer are not scientific acceptance.</p>',
        '<p>Unselected records are preserved structurally. Shared symbols can '
        'still change their effective energies; their thermodynamic effects '
        'and alloy/interphase behavior are not checked.</p>',
        '<p>Known fitted-versus-exported Cp discrepancies and unresolved source '
        'reference/SER conventions are retained below, not corrected or accepted.</p>',
        '<h2>Implementation and review evidence</h2>',
        '<pre>' + escape(json.dumps(evidence, indent=2, allow_nan=False)) + '</pre>',
        '<h2>Target transfer and XML round-trip</h2>', *figures,
        '</body></html>',
    ]
    (directory / "report.html").write_text("\n".join(text), encoding="utf-8")
