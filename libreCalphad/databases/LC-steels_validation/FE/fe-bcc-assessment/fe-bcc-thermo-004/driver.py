"""Fit equal-weight Fe BCC SM with a separately imposed H(298.15 K)=0."""

import argparse
import base64
from copy import deepcopy
import hashlib
from html import escape
import json
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from pycalphad import Database

from libreCalphad.databases.endmember_implementation import verify_implementation_roundtrip
from libreCalphad.fitting.persistence import _software_versions
from libreCalphad.fitting.unary_trial import _candidate, _require_candidate_target, _stage


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent / "librecalphad"
BASE = ROOT / "fe-bcc-baseline-002"
REVIEW = ROOT / "fe-bcc-energy-review-001"
CANDIDATE = ROOT / "fe-bcc-003"
OUT = ROOT / "fe-bcc-thermo-004"
TREF = 298.15
INPUTS = ("seed.xml", "LCRefstates.json", "LCSERparams.json", "refstate.py", "source-models.json")
CODE = ("fitting/unary_trial.py", "fitting/_unary_trial_worker.py",
        "fitting/thermochemical.py", "models/energy.py", "databases/db_utils.py")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(root):
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    assert manifest["completion_status"] == "complete" and not (root / ".incomplete").exists()
    for name, evidence in manifest["files"].items():
        path = root / name
        assert path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
        assert digest(path.read_bytes()) == evidence["sha256"], name
    return raw


def errors(rows, key):
    residual = [r[key] - r["observed"] for r in rows if r[key] is not None]
    return {"count": len(residual), "bias": float(np.mean(residual)),
            "rmse": float(np.sqrt(np.mean(np.square(residual))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-archived-inputs", action="store_true", required=True)
    parser.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    sources = {root.name: verify(root) for root in (CANDIDATE, BASE, REVIEW)}
    hashes = {name: digest(raw) for name, raw in sources.items()}
    assert read(REVIEW / "manifest.json")["source_manifests"] == {
        CANDIDATE.name: hashes[CANDIDATE.name], BASE.name: hashes[BASE.name],
    }
    baseline = read(BASE / "baseline.json")
    assert baseline["candidate_manifest_sha256"] == hashes[CANDIDATE.name]
    candidate = _candidate(CANDIDATE)
    spec = read(BASE / "baseline/specification.json")
    _require_candidate_target(candidate, spec)
    assert spec["phase"] == "BCC_A2" and spec["reference_role"] == "stable"
    config = read(BASE / "baseline/models.json")
    assert config["xiong"]["p"] == [0.37, "fix"]
    before = read(BASE / "baseline/evaluation.json")
    assert not before["rows"]
    rows = read(REVIEW / "energy-observation-comparison.json")
    observed_sm = [r for r in rows if r["output"] == "SM"]
    assert len(observed_sm) == 16 and all(r["predicted"] is not None for r in observed_sm)
    h298 = next(r["predicted"] for r in before["grid"]
                if r["output"] == "HM" and r["temperature"] == TREF)
    assert h298 == read(REVIEW / "review.json")["baseline_H298_J_per_mol_Fe"]
    delta_h = -h298
    # Closed-form equal-weight least squares for just S: H is fixed exactly by
    # convention, not fitted or introduced as a synthetic observation.
    delta_s = float(np.mean([r["observed"] - r["predicted"] for r in observed_sm]))
    corrected = deepcopy(config)
    for key, delta in (("HM", delta_h), ("SM", delta_s)):
        assert corrected["offset"][key][1:] == ["fix"]
        corrected["offset"][key][0] += delta
    assert {k: v for k, v in config.items() if k != "offset"} == {
        k: v for k, v in corrected.items() if k != "offset"}
    inputs = {name: (BASE / "inputs" / name).read_bytes() for name in INPUTS}
    live_observations = [
        {k: r[k] for k in ("source", "reference", "temperature", "pressure",
                          "output", "observed", "reference_temperature")} for r in rows
    ]
    OUT.mkdir()
    marker = OUT / ".incomplete"
    marker.touch()
    (OUT / "inputs").mkdir()
    for name, raw in {**inputs, **{f"{n}.manifest.json": r for n, r in sources.items()}}.items():
        (OUT / "inputs" / name).write_bytes(raw)
    for name in CODE:
        target = OUT / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO / "libreCalphad" / name).read_bytes())
    (OUT / "driver.py").write_bytes(Path(__file__).read_bytes())
    (OUT / "candidate.json").write_bytes((CANDIDATE / "candidate.json").read_bytes())
    write(OUT / "observations.json", live_observations)
    registry = json.loads(inputs["LCRefstates.json"])
    stage = OUT / "corrected"
    after = _stage(stage, corrected, registry, inputs["LCSERparams.json"],
                   inputs["refstate.py"], {**spec, "baseline_only": False})
    assert len(after["rows"]) == len(rows)
    assert (stage / "plugin/LCSERparams.json").read_bytes() == inputs["LCSERparams.json"]
    staged_registry = read(stage / "plugin/LCRefstates.json")
    old_staged = read(BASE / "baseline/plugin/LCRefstates.json")
    assert staged_registry == {**old_staged, "FE": corrected}
    assert (stage / "native-seed.xml").read_bytes() == (BASE / "baseline/native-seed.xml").read_bytes()
    old_xml = Database(BASE / "baseline/database.xml")
    new_xml = Database(stage / "database.xml")
    assert old_xml.symbols["GHSERFE"] != new_xml.symbols["GHSERFE"]
    old_xml.symbols["GHSERFE"] = new_xml.symbols["GHSERFE"]
    structural = verify_implementation_roundtrip(old_xml, new_xml)
    grid_checks = {}
    shifts = {"CPM": lambda t: 0., "GM": lambda t: delta_h-t*delta_s,
              "HM": lambda t: delta_h, "SM": lambda t: delta_s}
    for side in ("before", "after"):
        old_values = before["roundtrip"][side]
        new_values = after["roundtrip"][side][len(rows):]
        result = {k: [] for k in shifts}
        for a, b, x, y in zip(before["grid"], after["grid"], old_values, new_values, strict=True):
            key = a["output"]
            assert (key, a["temperature"]) == (b["output"], b["temperature"])
            result[key].append(abs(y-x-shifts[key](a["temperature"])))
        grid_checks[side] = {k: max(v) for k, v in result.items()}
    assert max(grid_checks["before"].values()) < 1e-7
    assert max(grid_checks["after"].values()) < 1e-7
    h_after = next(r["predicted"] for r in after["grid"]
                   if r["output"] == "HM" and r["temperature"] == TREF)
    assert abs(h_after) < 1e-7
    comparison = []
    for old, new in zip(rows, after["rows"], strict=True):
        keys = ("source", "temperature", "output", "observed")
        assert all(old[k] == new[k] for k in keys)
        value = new["predicted"]
        if old["output"] == "GM":
            value -= h_after
        comparison.append({**old, "predicted_before": old["predicted"],
                           "predicted_after": value, "residual_after": value-old["observed"],
                           "used_for_fit": old["output"] == "SM",
                           "calibration_weight": 1. if old["output"] == "SM" else None})
    unchanged = {out: max(abs(r["predicted_after"]-r["predicted_before"])
                          for r in comparison if r["output"] == out) for out in ("DH", "DS")}
    assert max(unchanged.values()) < 1e-7
    sm = [r for r in comparison if r["used_for_fit"]]
    assert max(abs(r["predicted_after"] - r["predicted_before"] - delta_s) for r in sm) < 1e-7
    metrics = {}
    for output in ("SM", "GM", "DH", "DS"):
        selected = [r for r in comparison if r["output"] == output]
        metrics[output] = {side: errors(selected, f"predicted_{side}") for side in ("before", "after")}
    fit = {
        "role": "stable_unary_Gibbs_candidate_fixed_H_reference_fitted_SM",
        "assessment_status": "unapproved", "candidate_outcome": candidate["outcome"],
        "Cp_candidate_manifest_sha256": hashes[CANDIDATE.name],
        "target": baseline["target"], "basis": baseline["normalization_basis"],
        "reference": "User-selected H_BCC(298.15 K)=0; absolute SM; no fitted H anchor.",
        "delta_H_J_per_mol_Fe": delta_h, "delta_S_J_per_mol_Fe_K": delta_s,
        "baseline_H298_J_per_mol_Fe": h298, "corrected_H298_J_per_mol_Fe": h_after,
        "SM_fit": {"point_count": len(sm), "weight_per_row": 1.0,
                   "formula": "mean(S_observed - S_baseline)",
                   "objective": "sum((S_predicted_after - S_observed)^2)",
                   "rank": 1, "fitted_parameter_count": 1},
        "metrics": metrics, "fixed_model_offsets": corrected["offset"],
        "affine_transfer_max_abs_by_output": grid_checks, "unchanged_increments_max_abs": unchanged,
        "corrected_roundtrip_by_output": after["roundtrip"]["by_output"],
        "stored_content_comparison_except_GHSERFE": structural,
        "known_Cp_boundary_effects": baseline["probes"],
        "shared_symbol_consumers": baseline["shared_symbol_consumers"],
        "limitations": [
            "No Cp refit, experimental enthalpy anchor, SER reconciliation, or live changes.",
            "Hultgren GM is compared provisionally as G(T)−H(298.15 K); not fitted.",
            "DH/DS are diagnostic only; interphase/alloy effects, including GAS, were not evaluated.",
            "The known XML rounding branch flip at exact Tc and melt-boundary Cp mismatch are unchanged.",
            "This explicit-reference review is not a standard joint-offset trial for automatic implementation.",
        ],
    }
    write(OUT / "offset-fit.json", fit)
    write(OUT / "observation-comparison.json", comparison)
    fig, (left, right) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    try:
        t = [r["temperature"] for r in sm]
        left.scatter(t, [r["observed"] for r in sm], label="Hultgren absolute SM")
        for side in ("before", "after"):
            left.plot(t, [r[f"predicted_{side}"] for r in sm], label=side.capitalize())
            right.plot(t, [r[f"predicted_{side}"]-r["observed"] for r in sm], label=side.capitalize())
        right.axhline(0., color="black", linewidth=.7)
        left.set(ylabel="SM (J/(mol Fe K))")
        right.set(xlabel="Temperature (K)", ylabel="Residual (J/(mol Fe K))")
        left.legend()
        right.legend()
        fig.tight_layout()
        fig.savefig(OUT / "SM.png", dpi=160)
    finally:
        plt.close(fig)
    heading = "Fe BCC fixed-reference entropy fit"
    lines = [
        "Unapproved disposable Gibbs candidate for fe-bcc-003; no change to fitted Cp or live files.",
        f"H(298.15 K)=0 by convention: ΔH={delta_h:+.9f} J/mol Fe; XML H(298.15 K)={h_after:.3g}.",
        f"Equal-weight fit on {len(sm)} SM observations: ΔS={delta_s:+.9f} J/(mol Fe K).",
        f"Maximum Cp change after XML relative to the baseline on the same grid: {grid_checks['after']['CPM']:.3g}.",
        *fit["limitations"],
    ]
    table = ["| Output | n | RMSE before | RMSE after | Unit |", "|---|---:|---:|---:|---|"]
    for output, summary in metrics.items():
        unit = "J/(mol Fe K)" if output in ("SM", "DS") else "J/mol Fe"
        table.append(f"| {output} | {summary['before']['count']} | {summary['before']['rmse']:.6g} | "
                     f"{summary['after']['rmse']:.6g} | {unit} |")
    (OUT / "report.md").write_text("\n".join(
        [f"# {heading}", "", *[f"- {line}" for line in lines], "", *table, "", "![SM fit](SM.png)", ""]
    ), encoding="utf-8")
    encoded = base64.b64encode((OUT / "SM.png").read_bytes()).decode("ascii")
    (OUT / "report.html").write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{escape(heading)}</title>'
        '<style>body{font:16px system-ui;max-width:1000px;margin:2rem auto}img{max-width:100%}</style>'
        f"<body><h1>{escape(heading)}</h1><ul>"
        + "".join(f"<li>{escape(line)}</li>" for line in lines)
        + f"</ul><pre>{escape(chr(10).join(table))}</pre>"
        + f'<img alt="SM fitted versus measurements and residuals" src="data:image/png;base64,{encoded}"></body></html>',
        encoding="utf-8",
    )
    assert all(verify(p) == sources[p.name] for p in (CANDIDATE, BASE, REVIEW))
    write(OUT / "manifest.json", {
        "completion_status": "complete", "assessment_status": "unapproved", "role": fit["role"],
        "source_manifests": hashes, "software_versions": _software_versions(),
        "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "files": {p.relative_to(OUT).as_posix(): {"sha256": digest(p.read_bytes())}
                  for p in sorted(OUT.rglob("*")) if p.is_file() and p != marker},
    })
    marker.unlink()
    verify(OUT)
    print(json.dumps(fit, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
