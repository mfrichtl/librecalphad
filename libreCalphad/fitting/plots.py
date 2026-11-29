"""Headless plots of supplied fit evidence; no model reconstruction or evaluation."""

from bisect import bisect_left
from itertools import groupby
from pathlib import Path

from libreCalphad.fitting.diagnostics import _finite


def _groups(points):
    labels = sorted({p["reference"] for p in points if not p["synthetic"]},
                    key=lambda label: (label is None, label))
    groups = [
        (label if label is not None else "Unknown reference",
         [p for p in points if not p["synthetic"] and p["reference"] == label], False)
        for label in labels
    ]
    synthetic = [p for p in points if p["synthetic"]]
    if synthetic:
        groups.append(("Synthetic targets (not measurements)", synthetic, True))
    return groups


def _scatter(ax, points, x, y, colors, *, relative_percent=False):
    count = 0
    for label, group, synthetic in _groups(points):
        usable = [p for p in group if _finite(p[x]) and _finite(p[y])]
        if usable:
            ax.scatter(
                [p[x] for p in usable],
                [p[y] * (100 if relative_percent else 1) for p in usable],
                label=label, marker="x" if synthetic else "o", s=18,
                color="0.45" if synthetic else colors[group[0]["reference"]],
            )
            count += len(usable)
    if not count:
        ax.text(0.5, 0.5, "No finite aligned data available", ha="center", va="center",
                transform=ax.transAxes)
    ax.grid(alpha=0.2)


def _prediction_line(ax, points, breaks=()):
    usable = sorted(
        (p for p in points if _finite(p["temperature"]) and _finite(p["predicted"])),
        key=lambda p: p["temperature"],
    )
    if usable:
        groups = groupby(usable, key=lambda p: bisect_left(breaks, p["temperature"]))
        for index, (_, group) in enumerate(groups):
            branch = list(group)
            ax.plot(
                [p["temperature"] for p in branch], [p["predicted"] for p in branch],
                color="black", linewidth=1, marker="_" if len(branch) == 1 and breaks else None,
                label="Predictions at objective rows" if index == 0 else None,
            )
    else:
        ax.text(0.5, 0.85, "Predictions unavailable", ha="center",
                transform=ax.transAxes)


def _figure(title, panels):
    # Avoid pyplot's global figure registry and backend state. Each figure owns an
    # Agg canvas and is cleared in finally, including when writing fails.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 5) if panels == 2 else (7, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, panels, squeeze=False)[0]
    figure.suptitle(title)
    return figure, axes


def render_fit_plots(diagnostics: dict, directory: Path) -> list[str]:
    """Write three plot files, including explicit placeholders for unavailable data."""
    from matplotlib import colormaps

    directory = Path(directory)
    directory.mkdir()
    points = diagnostics["points"]
    labels = sorted({p["reference"] for p in points if not p["synthetic"]},
                    key=lambda label: (label is None, label))
    cmap = colormaps["tab20" if len(labels) <= 20 else "hsv"]
    colors = {
        label: cmap(index if len(labels) <= 20 else index / len(labels))
        for index, label in enumerate(labels)
    }
    title = f"Unapproved candidate — {diagnostics['outcome']}"
    title += (f"\nObjective rows: {len(points)}; finite observed/predicted pairs: "
              f"{sum(p['finite_pair'] for p in points)}. In-sample evidence only.")
    files = []

    figure, axes = _figure(title, 2)
    try:
        thresholds = diagnostics["temperature_breaks"]
        cutoff = thresholds[0] if thresholds else 100.0
        for ax, selected, label in (
            (axes[0], points, "Full objective temperature range"),
            (axes[1], [p for p in points if _finite(p["temperature"])
                       and p["temperature"] <= cutoff],
             f"Low-temperature detail: T ≤ {cutoff:g} K"),
        ):
            _scatter(ax, selected, "temperature", "observed", colors)
            _prediction_line(ax, selected, diagnostics.get("prediction_breaks", ()))
            ax.set(title=label, xlabel="Temperature (K)",
                   ylabel="Cp (declared measurement basis)")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize="x-small")
        figure.savefig(directory / "cp_fit.png", dpi=150)
        files.append("plots/cp_fit.png")
    finally:
        figure.clear()

    figure, axes = _figure(title, 2)
    try:
        for ax, field, ylabel in (
            (axes[0], "residual", "Predicted − observed Cp (declared basis)"),
            (axes[1], "relative_residual", "Relative residual (%)"),
        ):
            _scatter(ax, points, "temperature", field, colors,
                     relative_percent=field == "relative_residual")
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set(xlabel="Temperature (K)", ylabel=ylabel)
        axes[1].set_title("Observed zeros excluded; constraints counted in diagnostics")
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(fontsize="x-small")
        figure.savefig(directory / "residuals.png", dpi=150)
        files.append("plots/residuals.png")
    finally:
        figure.clear()

    figure, axes = _figure(title, 1)
    try:
        ax = axes[0]
        _scatter(ax, points, "observed", "predicted", colors)
        values = [p[key] for p in points for key in ("observed", "predicted")
                  if p["finite_pair"]]
        if values:
            ax.plot([min(values), max(values)], [min(values), max(values)],
                    color="black", linewidth=0.8, label="Identity")
        ax.set(xlabel="Observed Cp (declared basis)",
               ylabel="Predicted Cp (declared basis)")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize="x-small")
        figure.savefig(directory / "parity.png", dpi=150)
        files.append("plots/parity.png")
    finally:
        figure.clear()
    return files
