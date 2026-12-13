"""Fit-review bundles are isolated, descriptive, and never assessment promotion."""

import base64
import csv
from dataclasses import replace
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path

from libreCalphad.fitting import (
    CandidateFit, FitObjective, OptimizerDiagnostics,
    build_fit_diagnostics, fit_heat_capacity_candidate, save_candidate,
)
from libreCalphad.fitting import persistence
import pytest


@pytest.fixture
def candidate():
    return CandidateFit(
        coefficients={"einstein": {"theta": 300.}, "symbolic": {"a": 0.995}},
        objective=FitObjective(
            "relative_residual_norm", "L2 relative residuals", "dimensionless"
        ),
        objective_value=math.sqrt(0.03 + (0.5/46)**2),
        optimizer=OptimizerDiagnostics(
            performed=True, success=True, status=0, message="Converged.",
            method="Nelder-Mead", iterations=20, evaluations=40,
        ),
        predictions=[0., 11., 18., 33., 46.5],
        provenance={
            "normalization_basis": "J/mol/K on the declared measurement basis",
            "model_configuration": {
                "einstein": {"theta": [250, "fit"]},
                "symbolic": {"a": [0.5, [0., 1.], "fit"]},
            },
            "fitted_model_configuration": {
                "einstein": {"theta": [300., "fit", 0]},
                "symbolic": {"a": [0.995, [0., 1.], "fit", 1]},
            },
            "evaluation": {
                "scope": "legacy_objective_rows", "status": "evaluated",
                "temperature": [0., 50., 100., 500., 1900.],
                "observed_Cp": [0., 10., 20., 30., 46.],
                "reference": ["A", "A", "A", "B", "melt"],
                "synthetic": [False, False, False, False, True],
                "recomputed_objective": math.sqrt(0.03 + (0.5/46)**2),
            },
        },
    )


@pytest.mark.parametrize("model_evaluations", [None, 43])
@pytest.mark.parametrize("legacy_markdown_only", [False, True])
def test_completed_bundles_load_with_or_without_measured_counts(
    candidate, tmp_path, model_evaluations, legacy_markdown_only,
):
    from libreCalphad.fitting import load_candidate_snapshot

    candidate = replace(candidate, optimizer=replace(
        candidate.optimizer, model_evaluations=model_evaluations,
    ))
    bundle = save_candidate(candidate, tmp_path / "review")
    if legacy_markdown_only:
        # Construct a separate old-format fixture, writing its manifest last;
        # never mutate the completed source bundle to emulate an older one.
        source = bundle
        bundle = tmp_path / "legacy"
        bundle.mkdir()
        manifest = json.loads((source / "manifest.json").read_text())
        del manifest["files"]["report.html"]
        for name in manifest["files"]:
            target = bundle / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((source / name).read_bytes())
        (bundle / "manifest.json").write_text(json.dumps(manifest))
        assert not (bundle / "report.html").exists()
    before = {path.relative_to(bundle): path.read_bytes()
              for path in bundle.rglob("*") if path.is_file()}
    snapshot = load_candidate_snapshot(bundle)
    assert snapshot == candidate.to_dict()
    if model_evaluations is None:
        assert "model_evaluations" not in snapshot["optimizer"]
    else:
        assert snapshot["optimizer"]["model_evaluations"] == model_evaluations
    assert {path.relative_to(bundle): path.read_bytes()
            for path in bundle.rglob("*") if path.is_file()} == before


def test_goodness_of_fit_is_descriptive_and_separates_synthetic_data(candidate):
    report = build_fit_diagnostics(candidate)
    experimental = report["scopes"]["experimental"]
    assert report["assessment_status"] == "unapproved"
    assert report["residual_sign"] == "predicted - observed"
    assert experimental["point_count"] == 4
    assert experimental["absolute_error_count"] == 4
    assert experimental["relative_error_count"] == 3
    assert experimental["zero_match_count"] == 1
    assert experimental["absolute"] == pytest.approx({
        "bias": 0.5, "mae": 1.5, "rmse": math.sqrt(3.5),
        "median_absolute_error": 1.5, "max_absolute_error": 3.,
    })
    assert experimental["relative"]["rmse"] == pytest.approx(0.1)
    assert experimental["relative_sum_squares"] == pytest.approx(0.03)
    assert report["scopes"]["synthetic"]["point_count"] == 1
    assert report["scopes"]["synthetic"]["absolute"]["rmse"] == 0.5
    assert report["objective_comparison"]["diagnostic_recomputed"] == pytest.approx(
        candidate.objective_value
    )
    assert "accepted" not in report
    json.dumps(report, allow_nan=False)


def test_saved_prediction_break_splits_line_without_changing_metrics(
    candidate, tmp_path, monkeypatch,
):
    from matplotlib.axes import Axes

    branches = []
    plot = Axes.plot

    def record(axis, *args, **kwargs):
        if kwargs.get("color") == "black" and kwargs.get("linewidth") == 1:
            branches.append(tuple(args[0]))
        return plot(axis, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", record)
    bundle = save_candidate(candidate, tmp_path / "jump", prediction_breaks=(100.,))
    diagnostics = json.loads((bundle / "diagnostics.json").read_text())
    assert diagnostics.pop("prediction_breaks") == [100.]
    assert diagnostics == build_fit_diagnostics(candidate)
    assert branches == [(0., 50., 100.), (500., 1900.), (0., 50., 100.)]


@pytest.mark.parametrize("breaks", [(float("nan"),), (200., 100.), (100., 100.)])
def test_prediction_breaks_require_finite_increasing_values(candidate, breaks):
    with pytest.raises(ValueError, match="prediction_breaks"):
        build_fit_diagnostics(candidate, prediction_breaks=breaks)


def test_reference_and_temperature_contributions_expose_low_temperature_errors(
    candidate
):
    report = build_fit_diagnostics(candidate)
    references = report["by_reference"]
    assert [row["reference"] for row in references] == ["A", "B"]
    assert references[0]["experimental_objective_fraction"] == pytest.approx(2/3)
    assert references[1]["experimental_objective_fraction"] == pytest.approx(1/3)
    bins = report["by_temperature"]
    assert bins[0]["upper_exclusive"] == 100
    assert bins[0]["experimental"]["point_count"] == 2
    fraction = bins[0]["experimental"]["experimental_objective_fraction"]
    assert fraction == pytest.approx(1/3)
    assert bins[1]["lower_inclusive"] == 100
    assert bins[1]["experimental"]["point_count"] == 1
    assert bins[3]["synthetic"]["point_count"] == 1
    assert bins[-1]["experimental"]["status"] == "unavailable"
    assert bins[-1]["experimental"]["absolute"] is None
    assert bins[-1]["experimental"]["experimental_objective_fraction"] is None


def test_explicit_parameter_bounds_are_checked_but_defaults_are_not_inferred(candidate):
    report = build_fit_diagnostics(candidate)
    theta, a = report["parameters"]
    assert theta["bound_status"] == "not_checked"
    assert a["bound_status"] == "near_upper"
    assert a["requested_mode"] == a["effective_mode"] == "fit"
    assert a["fractional_bound_distances"] == pytest.approx([0.995, 0.005])
    assert report["bound_proximity_fraction"] == 0.01
    assert any("explicit bounds" in warning for warning in report["warnings"])


@pytest.mark.parametrize("value,status", [
    (-1., "outside"), (0., "at_lower"), (0.005, "near_lower"),
    (0.5, "interior"), (1., "at_upper"), (2., "outside"),
])
def test_parameter_bound_flags(candidate, value, status):
    report = build_fit_diagnostics(replace(
        candidate, coefficients={"symbolic": {"a": value}}
    ))
    assert report["parameters"][0]["bound_status"] == status


def test_changed_effective_fit_instruction_is_visible(candidate):
    provenance = candidate.to_dict()["provenance"]
    provenance["fitted_model_configuration"]["symbolic"]["a"] = [0.995, "fix"]
    report = build_fit_diagnostics(replace(candidate, provenance=provenance))
    assert report["parameters"][1]["bound_status"] == "not_checked"
    assert any("became fixed" in warning for warning in report["warnings"])


def test_zero_constraints_are_not_hidden_by_relative_rmse(candidate):
    result = replace(candidate, predictions=[1., 11., 18., 33., 46.5])
    report = build_fit_diagnostics(result)
    experimental = report["scopes"]["experimental"]
    assert experimental["relative"]["rmse"] == pytest.approx(0.1)
    assert experimental["zero_violation_count"] == 1
    assert experimental["relative_sum_squares"] == {
        "kind": "nonfinite", "value": "Infinity",
    }
    assert report["points"][0]["relative_residual"] is None
    assert any("zero" in warning for warning in report["warnings"])


def test_partial_nonfinite_evidence_is_never_reported_as_complete_metrics(candidate):
    result = replace(candidate, predictions=[0., float("nan"), 18., 33., 46.5])
    report = build_fit_diagnostics(result)
    summary = report["scopes"]["experimental"]
    assert report["outcome"] == "invalid"
    assert summary["status"] == "partial"
    assert summary["point_count"] == 4
    assert summary["absolute_error_count"] == 3
    assert summary["relative_sum_squares"] is None
    assert report["points"][1]["predicted"] == {"kind": "nonfinite", "value": "NaN"}
    assert report["points"][1]["residual"] is None
    json.dumps(report, allow_nan=False)


def test_nonfinite_temperature_is_unbinned_not_silently_dropped(candidate):
    provenance = candidate.to_dict()["provenance"]
    provenance["evaluation"]["temperature"][1] = {"kind": "nonfinite", "value": "NaN"}
    report = build_fit_diagnostics(replace(candidate, provenance=provenance))
    assert report["scopes"]["experimental"]["nonfinite_temperature_count"] == 1
    assert report["unbinned"]["experimental"]["point_count"] == 1
    assert report["by_temperature"][0]["experimental"]["point_count"] == 1


def test_unknown_references_and_zero_objective_fraction_are_explicit(candidate):
    provenance = candidate.to_dict()["provenance"]
    provenance["evaluation"]["reference"][0] = {"kind": "nonfinite", "value": "NaN"}
    result = replace(
        candidate, provenance=provenance, predictions=[0., 10., 20., 30., 46.]
    )
    report = build_fit_diagnostics(result)
    assert report["scopes"]["experimental"]["relative_sum_squares"] == 0
    assert report["by_reference"][-1]["reference"] is None
    assert all(row["experimental_objective_fraction"] is None
               for row in report["by_reference"])


@pytest.mark.parametrize("problem", [
    "missing", "scope", "length", "prediction", "mask",
])
def test_missing_or_misaligned_evidence_never_becomes_a_good_fit(candidate, problem):
    provenance = candidate.to_dict()["provenance"]
    predictions = candidate.predictions
    if problem == "missing":
        provenance.pop("evaluation")
    elif problem == "scope":
        provenance["evaluation"]["scope"] = "unknown"
    elif problem == "length":
        provenance["evaluation"]["temperature"].pop()
    elif problem == "prediction":
        predictions = predictions[:-1]
    else:
        provenance["evaluation"]["synthetic"][0] = 0
    report = build_fit_diagnostics(replace(
        candidate, provenance=provenance, predictions=predictions
    ))
    assert report["evaluation_issue"]
    assert report["scopes"]["experimental"]["status"] == "unavailable"
    assert report["scopes"]["experimental"]["absolute"] is None
    assert report["points"] == []


@pytest.mark.parametrize("breaks", [None, [1., 1.], [2., 1.], [float("inf")], [True]])
def test_invalid_temperature_breaks_are_rejected_before_writing(
    candidate, tmp_path, breaks
):
    destination = tmp_path / "candidate"
    with pytest.raises(ValueError, match="temperature_breaks"):
        save_candidate(candidate, destination, temperature_breaks=breaks)
    assert not destination.exists()


@pytest.mark.parametrize("fraction", [-1., 0.51, float("nan"), True])
def test_invalid_bound_proximity_is_rejected(candidate, fraction):
    with pytest.raises(ValueError, match="bound_proximity_fraction"):
        build_fit_diagnostics(candidate, bound_proximity_fraction=fraction)


def test_complete_bundle_contains_plots_metrics_snapshots_and_hashes(
    candidate, tmp_path
):
    import matplotlib.image as image
    import matplotlib.pyplot as plt

    before = candidate.to_dict()
    figures = plt.get_fignums()
    output = save_candidate(candidate, tmp_path / "run")
    assert candidate.to_dict() == before
    assert not (output / ".incomplete").exists()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["completion_status"] == "complete"
    assert manifest["assessment_status"] == "unapproved"
    assert manifest["candidate_outcome"] == "converged"
    assert manifest["software_versions"]["python"]
    assert json.loads((output / "candidate.json").read_text()) == before
    assert json.loads((output / "provenance.json").read_text()) == before["provenance"]
    diagnostics = json.loads((output / "diagnostics.json").read_text())
    assert diagnostics == build_fit_diagnostics(candidate)
    for name, evidence in manifest["files"].items():
        digest = hashlib.sha256((output / name).read_bytes()).hexdigest()
        assert digest == evidence["sha256"]
    assert set(manifest["files"]) == {
        "candidate.json", "diagnostics.json", "provenance.json", "report.md", "report.html",
        "residuals.csv", "plots/cp_fit.png", "plots/residuals.png", "plots/parity.png",
    }
    for name in ("cp_fit.png", "residuals.png", "parity.png"):
        pixels = image.imread(output / "plots" / name)
        assert pixels.shape[0] >= 700 and pixels.shape[1] >= 1000
        assert (pixels[..., :3] < 0.9).any()
    assert plt.get_fignums() == figures
    with (output / "residuals.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5
    assert rows[-1]["synthetic"] == "True"
    assert rows[0]["relative_residual"] == ""
    text = (output / "report.md").read_text()
    assert "Unapproved" in text and "near_upper" in text
    assert "experimental" in text and "synthetic" in text
    assert "plots/residuals.png" in text


class _HTMLReport(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.elements = []
        self.text = []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


def test_html_report_is_standalone_with_exact_saved_pngs(candidate, tmp_path):
    output = save_candidate(candidate, tmp_path / "review")
    text = (output / "report.html").read_text(encoding="utf-8")
    parsed = _HTMLReport(text)
    tags = [tag for tag, _ in parsed.elements]
    assert text.startswith("<!doctype html>")
    assert "style" in tags and "table" in tags
    assert not set(tags) & {"script", "link", "iframe", "object", "embed"}
    assert "@import" not in text and "url(" not in text
    images = [attrs for tag, attrs in parsed.elements if tag == "img"]
    assert len(images) == 3
    for attrs, filename in zip(images, ("cp_fit.png", "residuals.png", "parity.png")):
        assert attrs["alt"]
        prefix, payload = attrs["src"].split(",", 1)
        assert prefix == "data:image/png;base64"
        assert base64.b64decode(payload, validate=True) == (output / "plots" / filename).read_bytes()
    for _, attrs in parsed.elements:
        assert not any(name.lower().startswith("on") for name in attrs)
        assert "href" not in attrs
        assert "src" not in attrs or attrs["src"].startswith("data:image/png;base64,")
    visible = " ".join(parsed.text)
    for section in (
        "Optimizer", "Goodness of fit", "Per-reference", "Temperature-range",
        "Parameter review", "Review notes", "Plots",
    ):
        assert section in visible
    assert "experimental" in visible and "synthetic" in visible
    assert "near_upper" in visible and "not_checked" in visible
    assert "unapproved" in visible.lower()
    assert candidate.provenance["normalization_basis"] in visible


def test_html_report_escapes_dynamic_text(candidate, tmp_path):
    payload = '<script>alert("x")</script><img src=x onerror="bad"> & text'
    provenance = candidate.to_dict()["provenance"]
    provenance["normalization_basis"] = payload
    provenance["evaluation"]["reference"][0] = payload
    candidate = replace(
        candidate, coefficients={payload: {payload: 300.}}, provenance=provenance,
        optimizer=replace(candidate.optimizer, message=payload, method=payload),
    )
    output = save_candidate(candidate, tmp_path / "escaped")
    text = (output / "report.html").read_text(encoding="utf-8")
    assert payload not in text
    parsed = _HTMLReport(text)
    assert payload in " ".join(parsed.text)
    assert "script" not in [tag for tag, _ in parsed.elements]
    assert len([tag for tag, _ in parsed.elements if tag == "img"]) == 3
    assert all(not any(name.startswith("on") for name in attrs)
               for _, attrs in parsed.elements)


def test_candidate_model_equations_are_literal_in_both_reports(candidate, tmp_path):
    equations = "Cp = a*T for 0 < T < 6000 K\n<a> & no optimizer"
    output = save_candidate(candidate, tmp_path / "equations", model_equations=equations)
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "## Model equations" in markdown
    assert "\n".join("    " + line for line in equations.splitlines()) in markdown
    parsed = _HTMLReport((output / "report.html").read_text(encoding="utf-8"))
    assert "Model equations" in parsed.text and equations in parsed.text
    assert "a" not in [tag for tag, _ in parsed.elements]
    assert persistence.load_candidate_snapshot(output) == candidate.to_dict()


def test_html_report_retains_failed_nonfinite_and_partial_evidence(candidate, tmp_path):
    candidate = replace(
        candidate, objective_value=float("inf"),
        optimizer=replace(candidate.optimizer, success=False, message="Iteration limit."),
        predictions=[0., float("nan"), 18., 33., 46.5],
    )
    output = save_candidate(candidate, tmp_path / "partial")
    parsed = _HTMLReport((output / "report.html").read_text(encoding="utf-8"))
    visible = " ".join(parsed.text)
    assert "invalid" in visible and "False" in visible
    assert "Iteration limit." in visible and "Infinity" in visible
    assert "partial" in visible
    assert json.loads((output / "candidate.json").read_text()) == candidate.to_dict()


@pytest.mark.parametrize("kind", [
    "not_converged", "not_optimized", "invalid", "unavailable",
])
def test_unsuccessful_fixed_and_unavailable_candidates_still_get_review_bundles(
    candidate, tmp_path, kind
):
    if kind == "not_converged":
        candidate = replace(
            candidate, optimizer=replace(candidate.optimizer, success=False)
        )
    elif kind == "not_optimized":
        candidate = replace(candidate, optimizer=OptimizerDiagnostics(
            False, None, None, "All fixed.", None, iterations=0, evaluations=1,
        ))
    elif kind == "invalid":
        candidate = replace(
            candidate, coefficients={"model": {"a": float("nan")}}, predictions=[]
        )
    else:
        candidate = replace(candidate, provenance={})
    output = save_candidate(candidate, tmp_path / kind)
    assert (output / "manifest.json").is_file()
    assert (output / "report.md").is_file()
    html_report = (output / "report.html").read_text(encoding="utf-8")
    assert candidate.outcome in html_report
    assert html_report.count("data:image/png;base64,") == 3
    assert len(list((output / "plots").glob("*.png"))) == 3
    snapshot = json.loads((output / "candidate.json").read_text())
    assert snapshot == candidate.to_dict()
    report = json.loads((output / "diagnostics.json").read_text())
    if kind in ("invalid", "unavailable"):
        assert report["scopes"]["experimental"]["status"] == "unavailable"
        assert "unavailable" in html_report


@pytest.mark.parametrize("kind", ["directory", "file", "symlink", "dangling_symlink"])
def test_existing_destinations_are_never_overwritten(candidate, tmp_path, kind):
    destination = tmp_path / "run"
    target = tmp_path / "other"
    if kind == "directory":
        destination.mkdir()
        (destination / "user.txt").write_text("preserve")
    elif kind == "file":
        destination.write_text("preserve")
    else:
        if kind == "symlink":
            target.mkdir()
        destination.symlink_to(target, target_is_directory=True)
    with pytest.raises(FileExistsError):
        save_candidate(candidate, destination)
    if kind == "directory":
        assert (destination / "user.txt").read_text() == "preserve"
    elif kind == "file":
        assert destination.read_text() == "preserve"
    else:
        assert destination.is_symlink()


def test_missing_parent_is_not_created(candidate, tmp_path):
    with pytest.raises(FileNotFoundError):
        save_candidate(candidate, tmp_path / "missing" / "run")
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("failure", ["json", "plots", "html", "manifest"])
def test_failed_writes_preserve_evidence_and_cannot_look_complete(
    candidate, tmp_path, monkeypatch, failure
):
    from libreCalphad.fitting import plots

    original = persistence.write_json_atomic

    def writer(path, data, **kwargs):
        name = "diagnostics.json" if failure == "json" else "manifest.json"
        if Path(path).name == name:
            raise OSError("Simulated write failure")
        original(path, data, **kwargs)

    if failure in ("json", "manifest"):
        monkeypatch.setattr(persistence, "write_json_atomic", writer)
    elif failure == "html":
        original_write_text = Path.write_text

        def fail_html(path, *args, **kwargs):
            if path.name == "report.html":
                raise OSError("Simulated HTML write failure")
            return original_write_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail_html)
    else:
        def fail(*args):
            raise OSError("Simulated plot failure")
        monkeypatch.setattr(plots, "render_fit_plots", fail)
    output = tmp_path / "failed"
    with pytest.raises(OSError, match="Simulated"):
        save_candidate(candidate, output)
    assert (output / ".incomplete").is_file()
    assert (output / "candidate.json").is_file()
    assert not (output / "manifest.json").exists()
    if failure == "html":
        assert (output / "report.md").is_file()
        assert len(list((output / "plots").glob("*.png"))) == 3
    with pytest.raises(FileExistsError):
        save_candidate(candidate, output)


def test_adapter_without_reference_column_still_has_diagnostics(tmp_path):
    import pandas as pd

    candidate = fit_heat_capacity_candidate(
        pd.DataFrame({"temperature": [300., 600.], "Cp": [20., 25.]}),
        {"einstein": {"theta": [300., "fix"]}, "melt": {
            "T_melt": [1000., "fix"], "T_high": [4000., "fix"], "liquid_Cp": [46., "fix"],
        }}, normalization_basis="J/mol/K declared basis",
    )
    report = build_fit_diagnostics(candidate)
    assert report["scopes"]["experimental"]["point_count"] == 2
    assert report["scopes"]["synthetic"]["point_count"] == 0
    assert report["by_reference"][0]["reference"] is None
    bundle = save_candidate(candidate, tmp_path / "adapter")
    assert persistence.load_candidate_snapshot(bundle) == candidate.to_dict()


def test_version_collection_does_not_require_all_distributions(monkeypatch):
    def absent(name):
        raise persistence.PackageNotFoundError(name)
    monkeypatch.setattr(persistence, "version", absent)
    versions = persistence.fitting_software_versions()
    assert versions["numpy"] is None
    assert versions["python"]


def test_infinite_bounds_remain_unchecked_evidence_not_numeric_cutoffs(candidate):
    provenance = candidate.to_dict()["provenance"]
    bounds = [0., {"kind": "nonfinite", "value": "Infinity"}]
    provenance["model_configuration"]["symbolic"]["a"] = [0.5, bounds, "fit"]
    result = replace(candidate, provenance=provenance)
    report = build_fit_diagnostics(result)
    parameter = report["parameters"][1]
    assert parameter["explicit_bounds"] == bounds
    assert parameter["bound_status"] == "not_checked"
    assert result.to_dict()["provenance"] == provenance


def test_extreme_finite_errors_do_not_break_strict_json_diagnostics(candidate):
    provenance = candidate.to_dict()["provenance"]
    provenance["evaluation"]["observed_Cp"][1] = -1e308
    result = replace(candidate, provenance=provenance,
                     predictions=[0., 1e308, 18., 33., 46.5])
    report = build_fit_diagnostics(result)
    summary = report["scopes"]["experimental"]
    assert summary["status"] == "partial"
    assert report["points"][1]["residual"] == {
        "kind": "nonfinite", "value": "Infinity",
    }
    json.dumps(report, allow_nan=False)


def test_unbounded_temperature_scope_is_explicit(candidate):
    report = build_fit_diagnostics(candidate, temperature_breaks=())
    assert len(report["by_temperature"]) == 1
    scope = report["by_temperature"][0]
    assert scope["lower_inclusive"] is None and scope["upper_exclusive"] is None
    assert scope["experimental"]["point_count"] == 4


def test_save_preserves_inputs_and_builder_does_not_evaluate_models(
    candidate, tmp_path, monkeypatch
):
    from libreCalphad.models import energy, heat_capacity

    def forbidden(*args, **kwargs):
        pytest.fail("Review must not reevaluate, fit, or export models.")

    monkeypatch.setattr(heat_capacity, "fit_heat_capacity", forbidden)
    monkeypatch.setattr(heat_capacity, "_evaluate_heat_capacity", forbidden)
    monkeypatch.setattr(energy, "create_espei_custom_refstate_stable", forbidden)
    source = tmp_path / "source.json"
    source.write_text('{"keep": true}')
    before = candidate.to_dict()
    save_candidate(candidate, tmp_path / "new-run")
    assert source.read_text() == '{"keep": true}'
    assert candidate.to_dict() == before


def test_plot_failure_clears_its_figure(candidate, tmp_path, monkeypatch):
    from libreCalphad.fitting import plots

    class Figure:
        cleared = False

        def savefig(self, *args, **kwargs):
            raise OSError("Cannot write figure")

        def clear(self):
            self.cleared = True

    # The actual figure is created normally; inject a failing save to exercise
    # cleanup after axes, legends, and data have been populated.
    original = plots._figure
    figures = []

    def figure(*args):
        fig, axes = original(*args)
        monkeypatch.setattr(fig, "savefig", Figure().savefig)
        original_clear = fig.clear
        cleanup = Figure()

        def clear():
            cleanup.clear()
            original_clear()

        monkeypatch.setattr(fig, "clear", clear)
        figures.append(cleanup)
        return fig, axes

    monkeypatch.setattr(plots, "_figure", figure)
    with pytest.raises(OSError, match="Cannot write figure"):
        plots.render_fit_plots(build_fit_diagnostics(candidate), tmp_path / "plots")
    assert figures and all(fig.cleared for fig in figures)


def test_marker_removal_failure_is_not_an_apparently_complete_bundle(
    candidate, tmp_path, monkeypatch
):
    original = Path.unlink

    def unlink(path, *args, **kwargs):
        if path.name == ".incomplete":
            raise OSError("Cannot remove incomplete marker")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    output = tmp_path / "incomplete"
    with pytest.raises(OSError, match="Cannot remove incomplete marker"):
        save_candidate(candidate, output)
    assert (output / ".incomplete").is_file()
    assert (output / "manifest.json").is_file()


def test_documented_bundle_example(candidate, tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    text = (root / "docs/candidate-fitting.md").read_text()
    section = text.split("## Save a candidate review bundle", 1)[1]
    example = section.split("```python\n", 1)[1].split("```", 1)[0]
    validation_directory = Path("review-runs")
    (tmp_path / validation_directory).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    namespace = {"candidate": candidate}
    exec(compile(example, "save-candidate-example", "exec"), namespace)
    run_directory = namespace["run_directory"]
    assert run_directory.parent == validation_directory
    assert (run_directory / "plots/cp_fit.png").is_file()
    assert (run_directory / "report.md").is_file()
    assert (run_directory / "report.html").is_file()


def test_reference_colors_stay_consistent_when_zoom_omits_other_references(candidate):
    from libreCalphad.fitting import plots

    points = build_fit_diagnostics(candidate)["points"]
    colors = {"A": "blue", "B": "orange"}
    figure, axes = plots._figure("Synthetic test", 2)
    try:
        plots._scatter(axes[0], points, "temperature", "observed", colors)
        plots._scatter(axes[1], [p for p in points if p["reference"] == "B"],
                       "temperature", "observed", colors)
        full = next(c for c in axes[0].collections if c.get_label() == "B")
        zoom = next(c for c in axes[1].collections if c.get_label() == "B")
        assert full.get_facecolor().tolist() == zoom.get_facecolor().tolist()
    finally:
        figure.clear()
