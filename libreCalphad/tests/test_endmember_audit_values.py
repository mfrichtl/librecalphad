"""Unbounded model inputs stay numeric; report snapshots stay strict JSON."""

import json

import pytest

from libreCalphad.databases.endmember_audit_values import _model_snapshot


@pytest.mark.parametrize("bounds", [[0, float("inf")], [-float("inf"), float("inf")]])
def test_model_snapshots_preserve_infinity_without_mutating_inputs(bounds):
    value = {"compound": {"symbolic": {"temp_bounds": bounds, "a": [2, "fit"]}}}
    copied = _model_snapshot(value, "models")
    assert copied == value
    assert copied is not value
    copied["compound"]["symbolic"]["a"][0] = 3
    assert value["compound"]["symbolic"]["a"][0] == 2
    report = _model_snapshot(value, "models", for_report=True)
    assert report["compound"]["symbolic"]["temp_bounds"][-1] == {
        "kind": "nonfinite", "value": "Infinity",
    }
    if bounds[0] < 0:
        assert report["compound"]["symbolic"]["temp_bounds"][0] == {
            "kind": "nonfinite", "value": "-Infinity",
        }
    assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.mark.parametrize("value", [
    {"temp_bounds": [0, float("nan")]},
    {"temp_bounds": [float("nan"), 1000]},
    {"temp_bounds": float("inf")},
    {"temp_bounds": [float("inf")]},
    {"temp_bounds": [0, 1000, float("inf")]},
    {"temp_bounds": [0, [float("inf")]]},
    {"temp_bounds": [0, {"value": float("inf")}]},
    {"a": [float("inf"), "fit"]},
    {"a": [-float("inf"), "fit"]},
    {"variable_values": [float("inf")]},
    {"unrelated": float("inf")},
])
def test_nonfinite_values_outside_bound_endpoints_are_rejected(value):
    with pytest.raises(ValueError, match="finite.*temp_bounds"):
        _model_snapshot(value, "models")


@pytest.mark.parametrize("value", [
    {"temp_bounds": [0, "Infinity"]},
    {"temp_bounds": [0, {"kind": "nonfinite", "value": "Infinity"}]},
])
def test_strings_and_report_tags_are_never_decoded_into_numeric_bounds(value):
    assert _model_snapshot(value, "models") == value


def test_model_snapshots_keep_key_type_object_and_cycle_safeguards():
    with pytest.raises(ValueError, match="keys must be strings"):
        _model_snapshot({1: {"temp_bounds": [0, float("inf")]}}, "models")
    with pytest.raises(ValueError, match="JSON-compatible"):
        _model_snapshot({"a": object()}, "models")
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(ValueError, match="JSON-compatible"):
        _model_snapshot(cyclic, "models")
