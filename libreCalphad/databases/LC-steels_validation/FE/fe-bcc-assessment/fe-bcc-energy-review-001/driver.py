"""Combine the fixed BCC baseline export check with experimental comparisons."""

import base64
from collections import Counter
import hashlib
from html import escape
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pycalphad import Database

from libreCalphad.fitting.thermochemical import (
    evaluate_unary_rows, load_unary_thermochemical_data,
)
from libreCalphad.fitting.unary_trial import _candidate, _require_candidate_target


RESULTS = Path(__file__).resolve().parent
CANDIDATE = RESULTS / "fe-bcc-003"
BASELINE = RESULTS / "fe-bcc-baseline-002"
DATA = RESULTS.parent / "ESPEI-datasets/datasets/1-unary/Fe/non-equilibrium-thermochemical"
OUTPUT = RESULTS / "fe-bcc-energy-review-001"
PHASE, COMPONENTS, TREF = "BCC_A2", ["FE", "VA"], 298.15
TARGET = {"phase": PHASE, "configuration": COMPONENTS, "site_ratios": [1, 3]}
HULTGREN = "Hultgren (1973)"
UNITS = {"CPM": "J/(mol Fe K)", "SM": "J/(mol Fe K)", "DS": "J/(mol Fe K)",
         "DH": "J/mol Fe", "GM": "J/mol Fe"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_file(path):
    return json.loads(path.read_bytes())


def verify(path):
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    assert manifest["completion_status"] == "complete" and not (path / ".incomplete").exists()
    for name, evidence in manifest["files"].items():
        file = path / name
        assert file.resolve().is_relative_to(path.resolve()) and not file.is_symlink()
        assert digest(file.read_bytes()) == evidence["sha256"], name
    return raw


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare(candidate, export, samples):
    ev = candidate["provenance"]["evaluation"]
    grid = {r["temperature_K"]: r for r in export}
    rows = []
    for t, y, reference, synthetic, fitted in zip(
        ev["temperature"], ev["observed_Cp"], ev["reference"], ev["synthetic"],
        candidate["predictions"], strict=True,
    ):
        predicted = grid[t]["after_XML"] if t > 0 else None
        rows.append({"temperature": t, "observed": y, "reference": reference,
                     "output": "CPM", "synthetic": synthetic, "fitted": fitted,
                     "predicted": predicted, "export_before_XML": grid[t]["before_XML"] if t > 0 else None,
                     "fit_residual": fitted - y, "export_residual": None if predicted is None else predicted - y,
                     "status": "evaluated" if predicted is not None else "not_checked_nonpositive_temperature"})
    energy = [r for r in samples if r["output"] != "CPM"]
    assert all(r["pressure"] == 101325 for r in energy)
    gm = [r for r in energy if r["output"] == "GM"]
    assert gm and all(r["reference"] == HULTGREN for r in gm)
    baseline = Database(BASELINE / "baseline/database.xml")
    before = json_file(BASELINE / "baseline/evaluation.json")
    anchor = next(r["predicted"] for r in before["grid"] if r["output"] == "HM" and r["temperature"] == TREF)
    evaluated = evaluate_unary_rows(baseline, energy, phase=PHASE, components=COMPONENTS)
    for r in evaluated:
        if r["output"] == "GM":
            r["raw_model_G"] = r["predicted"]
            if r["predicted"] is not None:
                r["predicted"] -= anchor
            r["comparison"] = "provisional G(T)-H(298.15 K); diagnostic only, not a raw-G anchor"
        elif r["output"] in ("DH", "DS"):
            r["comparison"] = "same-phase increment from 298.15 K"
        else:
            r["comparison"] = "as supplied on the declared absolute reference"
        r["export_residual"] = None if r["predicted"] is None else r["predicted"] - r["observed"]
    return rows, evaluated, anchor


def statistics(rows, key):
    values = np.array([r[key] for r in rows if r[key] is not None])
    return {"compared": len(values), "total": len(rows),
            "bias": float(np.mean(values)), "rmse": float(np.sqrt(np.mean(values**2)))}


def plot(path, rows, output):
    fig, (ax, res) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    try:
        fields = ("observed", "predicted", "fitted") if output == "CPM" else ("observed", "predicted")
        for field in fields:
            selected = [r for r in rows if r[field] is not None]
            ax.scatter([r["temperature"] for r in selected], [r[field] for r in selected], s=9,
                       label={"observed": "Observations", "fitted": "Saved Cp fit",
                              "predicted": "XML baseline"}[field], alpha=0.7)
        for field, label in (("export_residual", "XML − observed"), ("fit_residual", "Fit − observed")):
            selected = [r for r in rows if r.get(field) is not None]
            if selected:
                res.scatter([r["temperature"] for r in selected], [r[field] for r in selected],
                            s=9, label=label, alpha=0.7)
        label = "GM diagnostic: G(T) − H(298.15 K), not a raw-G anchor" if output == "GM" else output
        ax.set_title(label)
        ax.set_ylabel(UNITS[output])
        res.set(xlabel="Temperature (K)", ylabel=f"Residual ({UNITS[output]})")
        res.axhline(0, color="black", lw=0.6)
        ax.legend()
        res.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def main():
    sources = {p.name: verify(p) for p in (CANDIDATE, BASELINE)}
    candidate = _candidate(CANDIDATE)
    _require_candidate_target(candidate, TARGET)
    baseline = json_file(BASELINE / "baseline.json")
    assert baseline["candidate_manifest_sha256"] == digest(sources[CANDIDATE.name])
    export = json_file(BASELINE / "Cp-comparison.json")
    input_data = load_unary_thermochemical_data(
        DATA, phase=PHASE, components=COMPONENTS, configuration=COMPONENTS,
        site_ratios=[1, 3], increment_reference_temperature=TREF,
    )
    inventory = input_data["inventory"]
    raw = {r["source"]: (DATA / r["source"]).read_bytes() for r in inventory}
    assert all(digest(raw[r["source"]]) == r["sha256"] for r in inventory)
    cp, rows, h298 = compare(candidate, export, input_data["observations"])
    experimental = [r for r in cp if not r["synthetic"]]
    live_cp = Counter((r["temperature"], r["observed"], r["reference"])
                      for r in input_data["observations"] if r["output"] == "CPM")
    saved_cp = Counter((r["temperature"], r["observed"], r["reference"]) for r in experimental)
    assert not saved_cp - live_cp
    classified = {k: [r for r in rows if r["output"] == k] for k in ("GM", "SM", "DH", "DS")}
    hultgren = {k: {r["temperature"]: r["observed"] for r in classified[k] if r["reference"] == HULTGREN}
                for k in ("GM", "DH", "SM")}
    identity = [{"temperature_K": t, "GM_minus_DH_plus_TS": g - (hultgren["DH"][t] - t*hultgren["SM"][t])}
                for t, g in sorted(hultgren["GM"].items())]
    assert not any(r["output"] == "HM" for r in rows)
    stats = {k: statistics(v, "export_residual") for k, v in {"CPM": experimental, **classified}.items()}
    fitted_cp = statistics(experimental, "fit_residual")
    eligible = [r for r in rows if r["output"] == "SM" and r["predicted"] is not None]
    assert eligible
    # Only the absolute entropy rows can anchor the calibration. Hultgren GM is
    # diagnostic-only, and same-phase DH/DS contribute zero sensitivity.
    design = np.tile([0., 1.], (len(eligible), 1))
    rank = int(np.linalg.matrix_rank(design))
    assert rank == 1
    summary = {
        "role": "precalibration_review_not_a_fit_candidate", "assessment_status": "unapproved",
        "target": TARGET, "reference_temperature_K": TREF,
        "baseline_H298_J_per_mol_Fe": h298,
        "dataset_only_offset_rank": rank, "eligible_anchor_observations": {"SM": len(eligible)},
        "anchor_sensitivity_H_then_S": [0., 1.],
        "offset_status": "not_fitted_missing_enthalpy_anchor",
        "metrics_by_output": stats, "saved_fitted_Cp_metrics": fitted_cp,
        "Hultgren_GM_identity_check": identity,
        "active_Cp_rows_not_in_saved_objective": [
            {"temperature": t, "observed": y, "reference": ref, "count": count}
            for (t, y, ref), count in sorted((live_cp - saved_cp).items())
        ],
        "native_export_boundary_evidence": baseline["probes"],
        "xml_roundtrip_by_output": baseline["roundtrip_by_output"],
        "limitations": [
            "No H/S correction, corrected database, scientific acceptance, or live changes.",
            "Hultgren GM comparison uses G(T)-H(298.15 K) provisionally, not as an offset anchor.",
            "Same-phase DH and DS do not constrain either affine offset.",
            "No active BCC HM observations; do not infer an enthalpy zero from seed or plugin SER.",
            "Interphase/unsupported datasets were inventoried but not evaluated.",
            "Residual statistics are unweighted and descriptive, not calibration weights or uncertainties.",
        ],
    }
    OUTPUT.mkdir()
    marker = OUTPUT / ".incomplete"
    marker.touch()
    for name, contents in (("review.json", summary), ("Cp-observation-comparison.json", cp),
                           ("energy-observation-comparison.json", rows), ("dataset-inventory.json", inventory),
                           ("Cp-export-comparison.json", export)):
        write_json(OUTPUT / name, contents)
    (OUTPUT / "driver.py").write_bytes(Path(__file__).read_bytes())
    for name, content in sources.items():
        (OUTPUT / f"{name}.manifest.json").write_bytes(content)
    for entry in inventory:
        if entry["status"] == "selected":
            target = OUTPUT / "datasets" / entry["source"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw[entry["source"]])
    checks = {"CPM": experimental, **classified}
    names = [f"{k}.png" for k in checks]
    for name, (output, data) in zip(names, checks.items(), strict=True):
        plot(OUTPUT / name, data, output)
    # Reuse the export-error plot from the same verified baseline, not a second export.
    names.append("Cp_export_error.png")
    (OUTPUT / names[-1]).write_bytes((BASELINE / "plots" / names[-1]).read_bytes())
    headline = "Fe BCC energy checks before H/S calibration"
    lines = [
        "Uses fe-bcc-003 and the existing disposable fe-bcc-baseline-002. Units are per mole of Fe atoms; VA excluded.",
        "Calibration not determined by the supplied data: rank 1 of 2. Only absolute SM anchors an offset.",
        "For Hultgren GM, 15 of 16 rows match DH - T*SM to within 1.2 J/mol Fe; the 300 K row differs by 36.2 J/mol Fe.",
        f"Baseline H(298.15 K) = {h298:.6f} J/mol Fe (as generated, not an accepted reference).",
        f"Experimental Cp RMSE: fitted {fitted_cp['rmse']:.6f}, XML baseline {stats['CPM']['rmse']:.6f} J/(mol Fe K).",
        "Cp export exceptions: -2.27917 J/(mol Fe K) at the original exact Tc (XML rounding changes the branch), "
        "and -0.71149 at 1811 K (fitter/export branch conventions differ).",
        "Synthetic Cp targets are kept in the row file but excluded from the plots and experimental statistics.",
        "Select an independent fixed-reference H anchor or an explicit enthalpy-zero convention before a corrected trial.",
        *summary["limitations"],
    ]
    table = ["| Output | Compared / supplied | Bias | RMSE | Units |", "|---|---:|---:|---:|---|"]
    for k, r in stats.items():
        table.append(f"| {k} | {r['compared']} / {r['total']} | {r['bias']:.6g} | {r['rmse']:.6g} | {UNITS[k]} |")
    text = ["# " + headline, "", *[f"- {line}" for line in lines], "", *table]
    (OUTPUT / "report.md").write_text("\n".join(
        [*text, "", *[f"![{n}]({n})" for n in names]]
    ) + "\n", encoding="utf-8")
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>' + escape(headline) + '</title>',
            '<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:1rem}'
            'img{max-width:100%}pre{white-space:pre-wrap}</style><body>',
            '<h1>' + escape(headline) + '</h1><ul>',
            *['<li>' + escape(line) + '</li>' for line in lines],
            '</ul><pre>' + escape("\n".join(table)) + '</pre>']
    for name in names:
        encoded = base64.b64encode((OUTPUT / name).read_bytes()).decode("ascii")
        html.append(f'<figure><img alt="{escape(name)}" src="data:image/png;base64,{encoded}"></figure>')
    (OUTPUT / "report.html").write_text("\n".join([*html, "</body></html>"]), encoding="utf-8")
    assert all(verify(p) == sources[p.name] for p in (CANDIDATE, BASELINE))
    assert all((DATA / name).read_bytes() == value for name, value in raw.items())
    write_json(OUTPUT / "manifest.json", {
        "completion_status": "complete", "role": summary["role"], "assessment_status": "unapproved",
        "source_manifests": {name: digest(value) for name, value in sources.items()},
        "files": {p.relative_to(OUTPUT).as_posix(): {"sha256": digest(p.read_bytes())}
                  for p in sorted(OUTPUT.rglob("*")) if p.is_file() and p != marker},
    })
    marker.unlink()
    verify(OUTPUT)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
