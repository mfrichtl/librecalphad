"""Paired solver evidence on isolated supplied data, never live assessments."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from libreCalphad.fitting import benchmark_heat_capacity_fits
from libreCalphad.fitting import benchmark


@pytest.fixture
def inputs():
    data = pd.DataFrame({"temperature": [600., 0., 300.], "Cp": [6., 0., 3.],
                         "reference": ["source-b", "source-a", "source-a"]})
    first = {"symbolic": {"expression": "a*T+b", "a": [0.005, [0., 0.05], "fit"],
                           "b": [0., "fix"]}}
    second = deepcopy(first)
    second["symbolic"]["a"][0] = 0.015
    return data, {"first": first, "second": second}


def run(inputs, **kwargs):
    return benchmark_heat_capacity_fits(
        *inputs, parameter_scales={"symbolic": {"a": 0.01}},
        normalization_basis="supplied test basis", **kwargs,
    )


def test_matched_arms_repeats_diagnostics_and_no_writes(inputs, tmp_path, monkeypatch):
    before_data, before_starts = inputs[0].copy(), deepcopy(inputs[1])
    monkeypatch.chdir(tmp_path)
    ticks = iter(range(24))
    monkeypatch.setattr(benchmark, "perf_counter", lambda: next(ticks))
    callbacks = []

    def callback(result):
        callbacks.append((result["start"], result["arm"], result["repeat"]))
        result["outcome"] = "caller mutation"

    result = run(inputs, on_result=callback, provenance={"sources": ["synthetic"]})
    assert len(result["runs"]) == len(callbacks) == 12
    assert len(result["groups"]) == 6
    assert result["assessment_status"] == "unapproved"
    assert result["objective_rows_sha256"] == benchmark._fingerprint(
        result["objective_rows"]
    )
    assert result["objective_rows"]["temperature"] == [0., 300., 600.]
    assert {r["arm"] for r in result["runs"]} == {
        "nelder_mead_unscaled", "nelder_mead_scaled", "trf_scaled",
    }
    assert [c[1] for c in callbacks[:3]] != [c[1] for c in callbacks[3:6]]
    for row in result["runs"]:
        assert row["outcome"] == "converged"
        assert row["elapsed_seconds"] == 1
        assert row["model_evaluations"] > 0
        assert row["candidate"]["coefficients"]["symbolic"]["a"] == pytest.approx(
            0.01, rel=1e-3,
        )
        assert bool(row["candidate"]["provenance"].get("parameter_scaling")) == (
            row["arm"] != "nelder_mead_unscaled"
        )
        assert {entry["reference"] for entry in row["diagnostics"]["by_reference"]} == {
            "source-a", "source-b",
        }
    assert all(group["comparable_repeats"] for group in result["groups"])
    assert all(group["identical_numerical_results"] for group in result["groups"])
    assert all(group["elapsed_seconds_median"] == 1 for group in result["groups"])
    pd.testing.assert_frame_equal(inputs[0], before_data)
    assert inputs[1] == before_starts
    assert list(tmp_path.iterdir()) == []
    json.dumps(result, allow_nan=False)


def test_errors_are_recorded_without_inventing_counts_or_retrying(inputs, monkeypatch):
    fit = benchmark.fit_heat_capacity_candidate
    calls = []

    def failing(*args, **kwargs):
        calls.append(kwargs["optimizer_backend"])
        if kwargs["optimizer_backend"] == "least-squares":
            raise ValueError("Unsupported trial point.")
        return fit(*args, **kwargs)

    monkeypatch.setattr(benchmark, "fit_heat_capacity_candidate", failing)
    result = run(inputs)
    assert len(calls) == 12
    failures = [row for row in result["runs"] if row["error"]]
    assert len(failures) == 4
    for row in failures:
        assert row["outcome"] == "error"
        assert row["candidate"] is row["diagnostics"] is None
        assert row["model_evaluations"] is None
        assert row["error"] == {
            "type": "ValueError", "message": "Unsupported trial point.",
        }
    for group in result["groups"]:
        if group["arm"] == "trf_scaled":
            assert group["error_count"] == 2
            assert not group["comparable_repeats"]
            assert group["identical_numerical_results"] is None


@pytest.mark.parametrize("change", ["bounds", "fixed", "expression", "mode"])
def test_confounded_starts_rejected_before_fitting(inputs, monkeypatch, change):
    second = inputs[1]["second"]["symbolic"]
    if change == "bounds":
        second["a"][1] = [0., 0.1]
    elif change == "fixed":
        second["b"][0] = 0.5
    elif change == "expression":
        second["expression"] = "a*T**2+b"
    else:
        second["a"][-1] = "fix"
    monkeypatch.setattr(benchmark, "fit_heat_capacity_candidate",
                        lambda *a, **k: pytest.fail("fitted"))
    with pytest.raises(ValueError):
        run(inputs)


def test_changed_melt_rows_are_not_compared(monkeypatch):
    model = {
        "einstein": {"theta": [300., "fit"]},
        "melt": {"T_melt": [1000., "fix"], "T_high": [4000., "fix"],
                 "liquid_Cp": [46., "fix"]},
    }
    other = deepcopy(model)
    other["melt"]["T_melt"][0] = 1100.
    monkeypatch.setattr(benchmark, "fit_heat_capacity_candidate",
                        lambda *a, **k: pytest.fail("fitted"))
    with pytest.raises(ValueError, match="prepared rows must match"):
        benchmark_heat_capacity_fits(
            pd.DataFrame({"temperature": [500., 1050.], "Cp": [30., 40.]}),
            {"one": model, "two": other}, normalization_basis="test",
            parameter_scales={"einstein": {"theta": 300.}},
        )


def test_returned_objective_row_drift_aborts_instead_of_ranking(inputs, monkeypatch):
    fit = benchmark.fit_heat_capacity_candidate

    def drifting(*args, **kwargs):
        candidate = fit(*args, **kwargs)
        provenance = candidate.to_dict()["provenance"]
        provenance["evaluation"]["temperature"][0] = 1.
        return replace(candidate, provenance=provenance)

    monkeypatch.setattr(benchmark, "fit_heat_capacity_candidate", drifting)
    with pytest.raises(RuntimeError, match="changed benchmark objective rows"):
        run(inputs)


def test_callback_failures_propagate_without_further_fits(inputs):
    calls = []

    def callback(row):
        calls.append(row)
        raise OSError("Evidence write failed.")

    with pytest.raises(OSError, match="Evidence write failed"):
        run(inputs, on_result=callback)
    assert len(calls) == 1


def test_one_repeat_does_not_establish_repeatability(inputs):
    result = run(inputs, repeats=1)
    assert all(not group["comparable_repeats"] for group in result["groups"])
    assert all(group["identical_numerical_results"] is None
               for group in result["groups"])


@pytest.mark.parametrize("kwargs,error", [
    ({"repeats": True}, ValueError), ({"repeats": 0}, ValueError),
    ({"provenance": []}, TypeError), ({"on_result": False}, TypeError),
])
def test_invalid_options_fail_before_fitting(inputs, kwargs, error):
    with pytest.raises(error):
        run(inputs, **kwargs)


def test_import_remains_free_of_scientific_engines_and_plugins(tmp_path):
    root = Path(__file__).resolve().parents[2]
    code = "\n".join([
        "import sys", "sys.path.insert(0, sys.argv[1])",
        "from libreCalphad.fitting import benchmark_heat_capacity_fits",
        "assert not {'numpy','scipy','pandas','pycalphad','espei','refstate'}"
        ".intersection(sys.modules)",
    ])
    subprocess.run([sys.executable, "-B", "-c", code, str(root)], cwd=tmp_path,
                   capture_output=True, text=True, check=True)


@pytest.mark.parametrize("field", [
    "model_configuration", "normalization_basis", "objective",
])
def test_returned_model_basis_or_objective_drift_aborts(inputs, monkeypatch, field):
    fit = benchmark.fit_heat_capacity_candidate
    attempts = []

    def drifting(*args, **kwargs):
        candidate = fit(*args, **kwargs)
        attempts.append(1)
        if field == "objective":
            # The first returned objective establishes the comparison convention.
            if len(attempts) == 1:
                return candidate
            return replace(
                candidate, objective=replace(candidate.objective, units="other"),
            )
        provenance = candidate.to_dict()["provenance"]
        provenance[field] = "changed"
        return replace(candidate, provenance=provenance)

    monkeypatch.setattr(benchmark, "fit_heat_capacity_candidate", drifting)
    with pytest.raises(RuntimeError, match="changed benchmark"):
        run(inputs)


def test_unexpected_fit_errors_propagate(inputs, monkeypatch):
    def failing(*args, **kwargs):
        raise LookupError("Unexpected backend bug.")

    monkeypatch.setattr(benchmark, "fit_heat_capacity_candidate", failing)
    with pytest.raises(LookupError, match="Unexpected backend bug"):
        run(inputs)


def test_all_fixed_starts_are_not_misrepresented_as_solver_comparisons(inputs):
    inputs[1]["first"]["symbolic"]["a"] = [0.01, "fix"]
    with pytest.raises(ValueError, match="effective fitted coefficient"):
        run(inputs)


def test_unbounded_effective_windows_are_tagged_not_replaced(inputs):
    for models in inputs[1].values():
        models["symbolic"]["a"] = [models["symbolic"]["a"][0], "fit"]
    result = run(inputs, repeats=1)
    assert result["effective_physical_bounds"]["symbolic"]["a"] == [
        {"kind": "nonfinite", "value": "-Infinity"},
        {"kind": "nonfinite", "value": "Infinity"},
    ]
    json.dumps(result, allow_nan=False)


def test_documented_benchmark_example_executes():
    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs/heat-capacity-benchmarks.md").read_text()
    example = guide.split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {}
    exec(compile(example, "benchmark-example", "exec"), namespace)
    assert namespace["comparison"]["runs"]


def test_single_coefficient_constant_template_matches_independent_expectation():
    from libreCalphad.models import heat_capacity as hc
    import numpy as np

    data = pd.DataFrame({"temperature": [1200., 1800., 3200.], "Cp": [46., 46., 46.]})
    model = {"symbolic": {"expression": "Piecewise((capacity, T > 0), (0, True))",
                           "capacity": [40., [1., 100.], "fit"]}}
    params, _, args = hc._prepare_heat_capacity_fit(data, model)
    np.testing.assert_array_equal(hc._evaluate_heat_capacity(params, args), [40.] * 3)
    report = benchmark_heat_capacity_fits(
        data, {"declared": model}, parameter_scales={"symbolic": {"capacity": 50.}},
        normalization_basis="supplied test basis", repeats=1,
    )
    for row in report["runs"]:
        assert row["outcome"] == "converged"
        value = row["candidate"]["coefficients"]["symbolic"]["capacity"]
        np.testing.assert_allclose(row["candidate"]["predictions"], [value] * 3)
        assert value == pytest.approx(46., abs=0.01)


def test_named_constant_benchmark_matches_declared_model():
    data = pd.DataFrame({"temperature": [1200., 1800., 3200.], "Cp": [46.] * 3})
    model = {"symbolic": {"expression": "c+slope*T", "c": [40., [1., 100.], "fit"],
                           "slope": [0., "fix"], "variable_values": [-999., 2.]}}
    report = benchmark_heat_capacity_fits(
        data, {"declared": model}, parameter_scales={"symbolic": {"c": 50.}},
        normalization_basis="supplied test basis", repeats=1,
    )
    for row in report["runs"]:
        assert row["outcome"] == "converged"
        candidate = row["candidate"]
        value = candidate["coefficients"]["symbolic"]["c"]
        assert value == pytest.approx(46., abs=0.01)
        assert candidate["predictions"] == [value] * 3
