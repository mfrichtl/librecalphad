"""Offsets are identifiable only from offset-sensitive observations."""

from copy import deepcopy
import json

import pytest

from libreCalphad.fitting.offsets import fit_thermochemical_offsets


def fit(rows, **kwargs):
    return fit_thermochemical_offsets(
        rows, scales=kwargs.pop("scales", {"GM": 1000, "HM": 1000, "SM": 1,
                                         "DH": 1000, "DS": 1}),
        reference_convention="fixed declared enthalpy zero; absolute entropy",
        normalization_basis="per mole atoms, supplied", **kwargs,
    )


def row(output, observed, predicted=0, t=500):
    return {"output": output, "observed": observed, "predicted": predicted,
            "temperature": t, "reference_temperature": 298.15,
            "source": "fixture", "reference": "fixture"}


def test_joint_g_s_recovers_both_offsets_with_all_increment_rows():
    rows = [row("GM", 1000 - 500*2), row("GM", 1000 - 1000*2, t=1000),
            row("SM", 2), row("DH", 200, 100), row("DS", 10, 9)]
    original = deepcopy(rows)
    result = fit(rows)
    assert result["rank"] == 2 and result["status"] == "determined"
    assert result["delta_H"] == pytest.approx(1000)
    assert result["delta_S"] == pytest.approx(2)
    assert result["summary"]["point_count"] == 5
    assert result["summary"]["before"]["rmse"] is None
    assert result["summary"]["before"]["bias"] is None
    for output in ("DH", "DS"):
        summary = result["by_output"][output]
        assert summary["sensitive_point_count"] == 0
        assert summary["before"] == summary["after"]
    assert rows == original
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("rows,rank", [
    ([row("DH", 100), row("DS", 20)], 0),
    ([row("HM", 100), row("HM", 120)], 1),
    ([row("SM", 1), row("SM", 2)], 1),
    ([row("GM", 100), row("GM", 120)], 1),
])
def test_rank_deficiency_does_not_produce_applicable_minimum_norm_offsets(rows, rank):
    result = fit(rows)
    assert result["status"] == "underdetermined"
    assert result["rank"] == rank
    assert result["delta_H"] is result["delta_S"] is None
    assert all(r["predicted_after"] is None for r in result["rows"])


def test_absolute_h_s_and_weighted_conflicting_g_use_explicit_scales():
    rows = [row("HM", 100), row("SM", 2), row("GM", -500)]
    rows[2]["weight"] = 4
    a = fit(rows)
    b = fit(rows, scales={"HM": 1, "SM": 1, "GM": 1e12})
    assert b["delta_H"] == pytest.approx(100)
    assert b["delta_S"] == pytest.approx(2)
    assert a["delta_H"] != pytest.approx(b["delta_H"])


def test_arbitrary_increment_errors_do_not_shift_offsets():
    absolute = [row("HM", 1234), row("SM", 4)]
    a = fit(absolute)
    b = fit(absolute + [row("DH", -1e8), row("DS", 2e6)])
    assert b["delta_H"] == pytest.approx(a["delta_H"])
    assert b["delta_S"] == pytest.approx(a["delta_S"])


@pytest.mark.parametrize("field,value", [("observed", float("nan")),
    ("predicted", float("inf")), ("temperature", 0), ("weight", 0),
    ("weight", -1), ("observed", True), ("output", "DH-BCC_A2-FCC_A1")])
def test_bad_rows_are_rejected(field, value):
    item = row("GM", 1)
    item[field] = value
    with pytest.raises(ValueError):
        fit([item])


@pytest.mark.parametrize("scales", [{}, {"HM": 0}, {"HM": float("inf")},
                                  {"HM": True}, {"HM": -1}])
def test_missing_or_invalid_scales_are_rejected(scales):
    with pytest.raises(ValueError):
        fit([row("HM", 1)], scales=scales)


def test_increment_reference_must_be_declared():
    item = row("DH", 1)
    item.pop("reference_temperature")
    with pytest.raises(ValueError, match="reference_temperature"):
        fit([item])


def test_zero_observations_are_not_divisors():
    result = fit([row("HM", 0, 1), row("SM", 0, 2)])
    assert result["delta_H"] == pytest.approx(-1)
    assert result["delta_S"] == pytest.approx(-2)


def test_gibbs_at_distinct_temperatures_can_determine_both_constants():
    result = fit([row("GM", 100, t=100), row("GM", -700, t=500)])
    assert result["rank"] == 2
    assert result["delta_H"] == pytest.approx(300)
    assert result["delta_S"] == pytest.approx(2)
