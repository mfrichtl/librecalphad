"""Offline presentation of implementation evidence, without acceptance policy."""

import base64
from html import escape
import json


def _table(headings, rows):
    def text(value):
        return escape("unavailable" if value is None else str(value))
    return ('<table><thead><tr>' + ''.join(f'<th>{text(h)}</th>' for h in headings)
            + '</tr></thead><tbody>' + ''.join(
                '<tr>' + ''.join(f'<td>{text(v)}</td>' for v in row) + '</tr>'
                for row in rows
            ) + '</tbody></table>')


def _context_report(directory, context):
    import matplotlib.pyplot as plt

    if context is None:
        return ['<h2>Experimental context and shared-reference effects</h2>',
                '<p>Not checked: no context dataset directory/mappings supplied.</p>']
    text = [
        '<h2>Experimental context and shared-reference effects</h2>',
        '<p>Descriptive comparisons only: these datasets are not fitted or used '
        'to recalibrate offsets. Signs, references, and normalization are caller '
        'declarations. Missing/unsupported data remain not checked.</p>',
        '<p>Coverage: ' + escape(str(context['coverage'])) + '</p>',
        '<h3>Dataset inventory</h3>',
        _table(('Source', 'Output', 'Phases', 'Status', 'Points'), (
            (e['source'], e.get('output'), e.get('phases'),
             e['status'], e['point_count'])
            for e in context['inventory'] if e.get('in_context')
        )),
        '<h3>Experimental residuals (not pooled across outputs or sources)</h3>',
        _table(('Source', 'Output', 'Points', 'Evaluated before', 'RMSE before',
                'Evaluated after', 'RMSE after'), (
            (s['source'], s['output'], s['point_count'], s['before']['evaluated_count'],
             s['before']['rmse'], s['after']['evaluated_count'], s['after']['rmse'])
            for s in context['by_source']
        )),
        '<h3>Shared-symbol consumer coverage</h3>',
        _table(('Phase', 'Constituents', 'Type', 'Mapped endpoints', 'Status'), (
            (c['phase'], c['constituent_array'], c['parameter_type'],
             c['mapped_endmembers'], c['thermodynamic_status'])
            for c in context['consumer_coverage']
        )),
        '<p>Phases without an endmember mapping: '
        + escape(str(context['unmapped_phases'])) + '</p>',
        '<details><summary>Comparison definitions and limitations</summary><pre>'
        + escape(json.dumps({'configuration': context['configuration'],
                             'limitations': context['limitations']},
                            indent=2, allow_nan=False)) + '</pre></details>',
    ]

    def embed(path, label):
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        text.append(f'<figure><figcaption>{escape(label)}</figcaption>'
                    f'<img alt="{escape(label, quote=True)}" '
                    f'src="data:image/png;base64,{encoded}"></figure>')

    for i, summary in enumerate(context['by_source']):
        selected = sorted([r for r in context['observations']
                           if r['source'] == summary['source']],
                          key=lambda r: r['temperature'])
        comparison = next(c for c in context['configuration']['comparisons']
                          if c['id'] == summary['comparison'])
        units = 'J/(mol K)' if comparison['property'] in ('CPM', 'SM') else 'J/mol'
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        try:
            ts = [r['temperature'] for r in selected]
            axes[0].scatter(ts, [r['observed'] for r in selected],
                            label='experimental', s=12)
            for label in ('before', 'after'):
                axes[0].plot(ts, [r[f'predicted_{label}'] for r in selected],
                             label=label)
                axes[1].plot(ts, [r[f'residual_{label}'] for r in selected],
                             label=label)
            axes[2].plot(ts, [r['change'] for r in selected], label='after − before')
            for ax, title in zip(axes, ('Property comparison', 'Predicted − observed',
                                       'Implementation effect')):
                ax.set_xlabel('Temperature (K)')
                ax.set_ylabel(f'{summary["output"]} ({units}; declared basis)')
                ax.set_title(title)
                ax.legend(fontsize=7)
            for j, field in ((1, 'residual_after'), (2, 'change')):
                if not any(r[field] is not None for r in selected):
                    axes[j].text(.5, .5, 'Evidence unavailable; see status/coverage',
                                 ha='center', transform=axes[j].transAxes, fontsize=8)
            fig.suptitle(f"Context review: {summary['output']}")
            fig.tight_layout()
            path = directory / 'plots' / f'context-data-{i:03d}.png'
            fig.savefig(path, dpi=140)
        finally:
            plt.close(fig)
        embed(path, f"{summary['source']} — {selected[0]['reference']}")
    for i, endpoint in enumerate(context['endmember_effects']):
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        try:
            for j, output in enumerate(('CPM', 'GM', 'HM', 'SM')):
                selected = [r for r in endpoint['rows'] if r['output'] == output]
                ts = [r['temperature'] for r in selected]
                for label in ('before', 'after'):
                    axes[0, j].plot(ts, [r[label] for r in selected], label=label)
                axes[1, j].plot(ts, [r['change'] for r in selected],
                                label='after − before')
                for ax in axes[:, j]:
                    ax.set_title(output)
                    ax.set_xlabel('Temperature (K)')
                    ax.legend(fontsize=7)
                    units = 'J/(mol K)' if output in ('CPM', 'SM') else 'J/mol'
                    ax.set_ylabel(f'{output} ({units}; per mole atoms)')
                if not any(r['change'] is not None for r in selected):
                    axes[1, j].text(.5, .5, 'Evidence unavailable', ha='center',
                                    transform=axes[1, j].transAxes, fontsize=8)
            fig.suptitle('Mapped endmember effect (not alloy validation)')
            fig.tight_layout()
            path = directory / 'plots' / f'context-endmember-{i:03d}.png'
            fig.savefig(path, dpi=140)
        finally:
            plt.close(fig)
        embed(path, f"{endpoint['id']}: {endpoint['target']}; "
              f"roles={endpoint['roles']}; "
              f"before={endpoint['before_status']}, after={endpoint['after_status']}")
    return text


def save_implementation_report(directory, evidence, rows, context=None):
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
        'overflow-wrap:anywhere;} figure {margin:1rem 0;}',
        'table {border-collapse:collapse;} td,th {border:1px solid #ccc;',
        'padding:.4rem;text-align:left;overflow-wrap:anywhere;}</style></head><body>',
        '<h1>Unapproved endmember implementation</h1>',
        '<p>Full-database review copy only. No live inputs were changed. '
        'Completion and numerical transfer are not scientific acceptance.</p>',
        '<p>Unselected records are preserved structurally. Shared symbols can '
        'still change their effective energies. Supplied context comparisons '
        'sample explicit endpoints only, not general alloy/interphase validation.</p>',
        '<p>Mode: ' + escape(evidence.get('mode', 'implementation_review'))
        + '. Hypothetical previews do not acknowledge shared effects or '
        'authorize implementation/promotion.</p>',
        '<p>Known fitted-versus-exported Cp discrepancies and unresolved source '
        'reference/SER conventions are retained below, not corrected or accepted.</p>',
        '<h2>Implementation and review evidence</h2>',
        '<pre>' + escape(json.dumps(evidence, indent=2, allow_nan=False)) + '</pre>',
        '<h2>Target transfer and XML round-trip</h2>', *figures,
        *_context_report(directory, context),
        '</body></html>',
    ]
    (directory / "report.html").write_text("\n".join(text), encoding="utf-8")
