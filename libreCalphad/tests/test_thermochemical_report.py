"""HTML reports embed their evidence without interpreting metadata as markup."""

import base64
from copy import deepcopy
from html.parser import HTMLParser

import pytest

from libreCalphad.fitting._thermochemical_report import PLOT_NAMES, render_trial_report


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a"
    "vr8AAAAASUVORK5CYII="
)


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.images = []
        self.content = []
        self.resources = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        attrs = dict(attrs)
        if tag == "img":
            self.images.append(attrs)
        self.resources.extend(value for key, value in attrs.items()
                              if key in ("src", "href"))

    def handle_data(self, data):
        self.content.append(data)


@pytest.fixture
def evidence():
    report = {
        "candidate_outcome": "not_converged", "review_reason": "Reviewed trial",
        "reference_convention": "Fixed enthalpy zero; absolute entropy",
        "normalization_basis": "Supplied basis",
        "scales": {"GM": 1000, "SM": 1},
        "max_absolute_Cp_export_difference": 0.5,
        "correction_verification": {"max_absolute_Cp_change": 1e-12},
        "baseline_roundtrip_by_output": {"GM": {"max_absolute_difference": 1e-9}},
        "corrected_roundtrip_by_output": {"GM": {"max_absolute_difference": 2e-9}},
        "not_checked": ["SER convention agreement", "assessment acceptance"],
    }
    fit = {
        "status": "determined", "delta_H": 123.5, "delta_S": 4.5, "rank": 2,
        "by_output": {"GM": {"point_count": 16, "sensitive_point_count": 16,
                             "before": {"rmse": 100}, "after": {"rmse": 1}}},
    }
    plots = {name: PNG for name in PLOT_NAMES}
    return report, fit, plots


def test_self_contained_html_embeds_every_png_and_retains_review_evidence(evidence):
    report, fit, plots = evidence
    original = deepcopy(evidence)
    html = render_trial_report(report, fit, plots)
    assert html.startswith("<!DOCTYPE html>")
    parsed = ReportParser()
    parsed.feed(html)
    assert len(parsed.images) == 7
    assert len(parsed.resources) == 7
    for image, name in zip(parsed.images, PLOT_NAMES):
        prefix, encoded = image["src"].split(",", 1)
        assert prefix == "data:image/png;base64"
        assert base64.b64decode(encoded, validate=True) == plots[name]
        assert image["alt"]
    assert "script" not in parsed.tags and "link" not in parsed.tags
    content = "".join(parsed.content)
    for value in ("not_converged", "not acceptance", "123.5", "4.5", "2/2",
                  "Residual scales", "offsets cancel", "not uncertainties",
                  "SER convention agreement", "baseline_roundtrip_by_output"):
        assert value in content
    assert evidence == original


def test_dynamic_metadata_is_text_not_active_html(evidence):
    report, fit, plots = evidence
    payload = '</p><script>alert("x")</script><img src="https://invalid.test/x"> & Δ'
    for key in ("candidate_outcome", "review_reason", "reference_convention",
                "normalization_basis"):
        report[key] = payload
    report["not_checked"] = [payload]
    report["correction_verification"] = {payload: payload}
    fit["status"] = payload
    fit["by_output"][payload] = fit["by_output"].pop("GM")
    html = render_trial_report(report, fit, plots)
    parsed = ReportParser()
    parsed.feed(html)
    assert "script" not in parsed.tags
    assert len(parsed.images) == 7
    assert all(value.startswith("data:image/png;base64,") for value in parsed.resources)
    assert payload in "".join(parsed.content)
    assert "&lt;script&gt;" in html
    assert '<img src="https://invalid.test/x">' not in html


def test_underdetermined_offsets_and_missing_metrics_remain_unavailable(evidence):
    report, fit, plots = evidence
    fit.update(status="underdetermined", rank=0, delta_H=None, delta_S=None)
    fit["by_output"]["HM"] = {"point_count": 0, "sensitive_point_count": 0,
                              "before": None, "after": None}
    report.update(correction_verification=None, corrected_roundtrip_by_output=None)
    html = render_trial_report(report, fit, plots)
    assert "underdetermined" in html and "0/2" in html
    assert "<td>unavailable</td>" in html
    assert "No parity pass is inferred" in html


@pytest.mark.parametrize("value", [None, b"not PNG", "not bytes"])
def test_invalid_or_missing_plot_evidence_is_refused(evidence, value):
    report, fit, plots = evidence
    if value is None:
        plots.pop("GM")
    else:
        plots["GM"] = value
    with pytest.raises(ValueError, match="GM"):
        render_trial_report(report, fit, plots)
