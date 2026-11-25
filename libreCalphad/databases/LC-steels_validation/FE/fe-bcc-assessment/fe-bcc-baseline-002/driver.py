"""Observation-free, disposable stable Fe BCC export review; no fitting."""

import argparse
import base64
from collections import Counter
import hashlib
from html import escape
import json
from pathlib import Path
import subprocess

import numpy as np
from pycalphad import Database, variables as v

from libreCalphad.databases.endmember_audit import EndmemberTarget
from libreCalphad.databases.endmember_implementation import (
    EndmemberImplementationPlan, _freeze, _metadata, _selected,
    inspect_endmember_symbol_impact,
)
from libreCalphad.databases.endmember_runtime_audit import (
    _expression_snapshot, _expressions_equal,
)
from libreCalphad.fitting._thermochemical_report import PLOT_NAMES
from libreCalphad.fitting.persistence import _software_versions
from libreCalphad.fitting.unary_trial import (
    _candidate, _export_models, _plots, _require_candidate_target, _stage,
)
from libreCalphad.models import heat_capacity as hc


RESULTS = Path(__file__).resolve().parent
REPO = RESULTS.parent / "librecalphad"
SOURCE = RESULTS / "fe-bcc-003"
FIT_INPUTS = RESULTS / "fe-bcc-002-inputs"
PRIOR_TRIAL = RESULTS / "fe-bcc-thermo-003"
OUTPUT = RESULTS / "fe-bcc-baseline-002"
BASIS = "Per mole of Fe atoms; vacancies excluded; J/mol Fe and J/(mol Fe K); no conversion."
TARGET = {"element": "FE", "phase": "BCC_A2", "components": ["FE", "VA"],
          "configuration": ["FE", "VA"], "site_ratios": [1, 3], "stable_symbol": "GHSERFE"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_verified(directory, files):
    manifest = (directory / "manifest.json").read_bytes()
    evidence = json.loads(manifest)
    if evidence["completion_status"] != "complete" or (directory / ".incomplete").exists():
        raise ValueError(f"Incomplete source: {directory.name}")
    result = {}
    for name in files:
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():
            raise ValueError(f"Unexpected source path: {name}")
        raw = path.read_bytes()
        if digest(raw) != evidence["files"][name]["sha256"]:
            raise ValueError(f"Source hash mismatch: {name}")
        result[name] = raw
    return result, manifest


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_cp(models, temperatures):
    temperatures = np.asarray(temperatures)
    return hc._evaluate_heat_capacity([], {
        "temperature_array": temperatures, "Cp_array": np.zeros(len(temperatures)),
        "models": models,
    })


def preservation(seed, generated, registry, generated_registry):
    plan = EndmemberImplementationPlan(
        target=EndmemberTarget("BCC_A2", [["FE"], ["VA"]]), site_ratios=[1, 3],
        parameter_types=["G", "THETA", "BMAGN", "TC"],
        absent_parameter_types=["NT", "GD"],
        symbols=["GHSERFE", "GBCCFE"], registry_keys=["FE", "FE-BCC_A2"],
        normalization_basis=BASIS, reference_convention="Provisional; no H/S anchors fitted.",
        review_reason="Read-only inventory of baseline changes and shared consumers.",
    )

    def untouched(db):
        return Counter(_freeze(dict(row)) for row in db._parameters.all() if not _selected(row, plan))

    def excluding(mapping, keys):
        return {key: value for key, value in mapping.items() if key not in keys}

    original_symbols = excluding(seed.symbols, plan.symbols)
    exported_symbols = excluding(generated.symbols, plan.symbols)
    raw_differences = sorted(name for name in original_symbols.keys() & exported_symbols.keys()
                             if original_symbols[name] != exported_symbols[name])
    tolerance = 1e-8

    def normalized(name):
        left, right = (_expression_snapshot(expr, "representation_normalized")
                       for expr in (original_symbols[name], exported_symbols[name]))
        return left is not None and right is not None and _expressions_equal(
            left[0], right[0], "representation_normalized", relative_tolerance=tolerance,
        )

    checks = {
        "unselected_parameter_records_exact_in_reloaded_xml": untouched(seed) == untouched(generated),
        "unselected_symbols_preserved_within_relative_tolerance":
            original_symbols.keys() == exported_symbols.keys() and all(map(normalized, raw_differences)),
        "seed_metadata_exact_in_reloaded_xml": _metadata(seed) == _metadata(generated),
        "unselected_registry_keys_exact":
            excluding(registry, plan.registry_keys) == excluding(generated_registry, plan.registry_keys),
    }
    return checks, raw_differences, tolerance, inspect_endmember_symbol_impact(seed, generated, plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-archived-inputs", action="store_true", required=True,
                        help="Acknowledge parsing verified local models and running the reviewed archived plugin copy.")
    parser.parse_args()

    historical_names = ("seed.xml", "LCRefstates.json", "LCSERparams.json", "refstate.py")
    archived, trial_manifest = read_verified(PRIOR_TRIAL, [f"inputs/{name}" for name in historical_names])
    definitions, fit_manifest = read_verified(FIT_INPUTS, ["FE-params.json"])
    candidate = _candidate(SOURCE)
    _require_candidate_target(candidate, TARGET)
    source_manifest = (SOURCE / "manifest.json").read_bytes()
    source_hash = digest(source_manifest)
    source_models = json.loads(definitions["FE-params.json"])["BCC_A2"]
    models = _export_models(candidate, source_models)
    if models["xiong"]["p"] != [0.37, "fix"]:
        raise ValueError("BCC p must remain fixed at 0.37.")
    ev = candidate["provenance"]["evaluation"]
    np.testing.assert_array_equal(evaluate_cp(models, ev["temperature"]), candidate["predictions"])
    tc = models["xiong"]["Tc"][0]
    tm = models["melt"]["T_melt"][0]
    grid = {float(t) for t in range(1, 2302, 5)} | {298.15}
    grid.update(t for t in ev["temperature"] if t > 0)
    boundaries = [source_models["xiong"]["Tc"][0], tc, tm]
    for t in boundaries:
        grid.update((t - 0.001, t, t + 0.001))
    spec = {**TARGET, "grid": sorted(grid), "pressure": 101325.0,
            "reference_role": "stable", "baseline_only": True}
    inputs = {name: archived[f"inputs/{name}"] for name in historical_names}
    inputs["source-models.json"] = definitions["FE-params.json"]
    inputs["source-candidate-manifest.json"] = source_manifest
    inputs["source-archived-trial-manifest.json"] = trial_manifest
    inputs["source-fit-input-manifest.json"] = fit_manifest
    inputs["source-candidate.json"] = (SOURCE / "candidate.json").read_bytes()
    if json.loads(inputs["source-candidate.json"]) != candidate:
        raise RuntimeError("Candidate changed during preflight.")

    OUTPUT.mkdir()
    marker = OUTPUT / ".incomplete"
    marker.touch()
    (OUTPUT / "inputs").mkdir()
    for name, raw in inputs.items():
        (OUTPUT / "inputs" / name).write_bytes(raw)
    (OUTPUT / "driver.py").write_bytes(Path(__file__).read_bytes())
    write_json(OUTPUT / "observations.json", [])
    registry = json.loads(inputs["LCRefstates.json"])
    stage = OUTPUT / "baseline"
    evidence = _stage(stage, models, registry, inputs["LCSERparams.json"], inputs["refstate.py"], spec)
    if (evidence["rows"] or (stage / "plugin/LCSERparams.json").read_bytes() != inputs["LCSERparams.json"]
        or (stage / "plugin/refstate.py").read_bytes() != inputs["refstate.py"]):
        raise RuntimeError("Unexpected observations or staged-source changes.")
    seed = Database(OUTPUT / "inputs/seed.xml")
    generated = Database(stage / "database.xml")
    checks, rounded, tolerance, consumers = preservation(
        seed, generated, registry, json.loads((stage / "plugin/LCRefstates.json").read_bytes()),
    )
    if not all(checks.values()):
        raise RuntimeError(f"Out-of-scope baseline changes: {checks}")
    grid_cp = [(row, evidence["roundtrip"]["before"][i])
               for i, row in enumerate(evidence["grid"]) if row["output"] == "CPM"]
    fitted = evaluate_cp(models, [row["temperature"] for row, _ in grid_cp])
    comparison = [
        {"temperature_K": row["temperature"], "fitted_Cp": float(cp), "before_XML": before,
         "after_XML": row["predicted"], "after_XML_minus_fitted": row["predicted"] - float(cp)}
        for (row, before), cp in zip(grid_cp, fitted, strict=True)
    ]
    write_json(OUTPUT / "Cp-comparison.json", comparison)
    checkpoints = {item["temperature_K"]: item for item in comparison}
    probes = [checkpoints[t + dt] for t in (tc, tm) for dt in (-0.001, 0., 0.001)]
    tc_records = [row for row in generated._parameters.all()
                  if row["phase_name"] == "BCC_A2" and row["parameter_type"] == "TC"]
    if len(tc_records) != 1 or tc_records[0]["parameter_order"] != 0:
        raise RuntimeError("Expected one order-zero BCC TC in reloaded XML.")
    stored_tc = float(tc_records[0]["parameter"].subs({v.T: 298.15}))
    tc_case = checkpoints[tc]
    at_stored_tc = checkpoints.get(stored_tc)
    without_tc = max((row for row in comparison if row["temperature_K"] != tc),
                     key=lambda row: abs(row["after_XML_minus_fitted"]))
    maximum = max(comparison, key=lambda row: abs(row["after_XML_minus_fitted"]))
    summary = {
        "role": "stable_unary_baseline_only_not_a_fit_candidate",
        "assessment_status": "unapproved", "candidate_outcome": candidate["outcome"],
        "candidate_manifest_sha256": source_hash, "target": TARGET,
        "normalization_basis": BASIS, "original_candidate_basis": candidate["provenance"]["normalization_basis"],
        "offset_status": "not_fitted",
        "offset_policy": "Retain named saved affine and melt-reference inputs; provisional, not anchors.",
        "thermochemical_observations": 0,
        "saved_objective_rows_reproduced_exactly": len(ev["temperature"]),
        "grid_temperature_count": len(grid), "max_absolute_discrepancy_row": maximum,
        "max_discrepancy_excluding_exact_original_Tc": without_tc,
        "probes": probes, "generation": evidence["generation"],
        "magnetic_XML_boundary": {
            "candidate_Tc_K": tc, "stored_Tc_K": stored_tc,
            "stored_minus_candidate_Tc_K": stored_tc - tc,
            "at_candidate_Tc": tc_case, "at_stored_Tc": at_stored_tc,
        },
        "roundtrip_by_output": evidence["roundtrip"]["by_output"],
        "preservation": checks, "shared_symbol_consumers": consumers,
        "unselected_symbol_comparison": {
            "raw_differences": rounded, "relative_tolerance": tolerance, "absolute_tolerance": 0.,
            "scope": "Archived seed versus stored baseline, not thermodynamic equivalence.",
        },
        "Cp_gas_constants": {"fitter": hc.R, "pycalphad": float(v.R)},
        "not_checked": ["H/S reference acceptance or offset calibration",
                        "scientific Cp acceptance or repair of the magnetic peak",
                        "shared-consumer alloy/interphase thermodynamics",
                        "all-record pre/post XML comparison of generated target records"],
    }
    write_json(OUTPUT / "baseline.json", summary)
    _plots(OUTPUT, evidence, None, fitted, baseline_only=True)
    heading = "Fe BCC baseline-only Cp export review"
    notes = [
        "Unapproved. No Cp refit, thermochemical observation selection, or H/S offset fit.",
        BASIS,
        f"Reproduced {len(ev['temperature'])} saved Cp rows exactly. "
        f"Compared {len(grid)} positive temperatures with the generated database.",
        f"Largest sampled Cp export discrepancy: {maximum['after_XML_minus_fitted']:+.8f} "
        f"J/(mol Fe K) at {maximum['temperature_K']:.8f} K.",
        f"XML round-trip max |Cp change|: "
        f"{evidence['roundtrip']['by_output']['CPM']['max_absolute_difference']:.4g} J/(mol Fe K).",
        f"XML stored Tc is {stored_tc:.16g} K versus {tc:.16g} K in the candidate. "
        "At the original exact Tc the rounded XML model is on the other side of the discontinuity.",
        f"Excluding that exact-temperature sample, largest export discrepancy: "
        f"{without_tc['after_XML_minus_fitted']:+.8f} J/(mol Fe K) "
        f"at {without_tc['temperature_K']:.8f} K.",
        "Seed and plugin SER are recorded separately; no reconciliation was attempted.",
        "See baseline.json for preservation, shared-symbol consumers, and limitations.",
    ]
    columns = ("T (K)", "Fitted Cp", "Generated before XML", "Generated after XML", "After XML − fitted")
    table = [[f"{value:.8f}" for value in probe.values()] for probe in probes]
    markdown = [f"# {heading}", "", *[f"- {line}" for line in notes], "",
                "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns),
                *["| " + " | ".join(row) + " |" for row in table], "",
                *[f"![{name}](plots/{name}.png)" for name in PLOT_NAMES]]
    (OUTPUT / "report.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    html = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        f"<title>{heading}</title>",
        "<style>body{font:16px system-ui;max-width:1200px;margin:auto;padding:2rem}"
        "img{max-width:100%}th,td{padding:.4em;border:1px solid #aaa}"
        "table{border-collapse:collapse}</style></head><body>",
        f"<h1>{heading}</h1><ul>",
        *[f"<li>{escape(line)}</li>" for line in notes],
        "</ul><table><thead><tr>" + "".join(f"<th>{escape(s)}</th>" for s in columns)
        + "</tr></thead><tbody>",
        *["<tr>" + "".join(f"<td>{escape(s)}</td>" for s in row) + "</tr>" for row in table],
        "</tbody></table>",
    ]
    for name in PLOT_NAMES:
        png = base64.b64encode((OUTPUT / "plots" / f"{name}.png").read_bytes()).decode("ascii")
        html.append(f'<figure><img alt="{name}" src="data:image/png;base64,{png}">'
                    f'<figcaption>{name}</figcaption></figure>')
    (OUTPUT / "report.html").write_text("\n".join([*html, "</body></html>"]), encoding="utf-8")
    if (_candidate(SOURCE) != candidate or (SOURCE / "manifest.json").read_bytes() != source_manifest
        or read_verified(PRIOR_TRIAL, list(archived)) != (archived, trial_manifest)
        or read_verified(FIT_INPUTS, list(definitions)) != (definitions, fit_manifest)
        or any((OUTPUT / "inputs" / name).read_bytes() != value for name, value in inputs.items())):
        raise RuntimeError("Source inputs changed during review.")
    code_names = ("fitting/unary_trial.py", "fitting/_unary_trial_worker.py",
                  "fitting/thermochemical.py", "models/energy.py", "models/heat_capacity.py",
                  "databases/db_utils.py")
    write_json(OUTPUT / "manifest.json", {
        "completion_status": "complete", "assessment_status": "unapproved", "role": summary["role"],
        "source_candidate_manifest_sha256": source_hash,
        "source_archived_trial_manifest_sha256": digest(trial_manifest),
        "source_fit_inputs_manifest_sha256": digest(fit_manifest),
        "software_versions": _software_versions(),
        "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "code_hashes": {name: digest((REPO / "libreCalphad" / name).read_bytes()) for name in code_names},
        "files": {p.relative_to(OUTPUT).as_posix(): {"sha256": digest(p.read_bytes())}
                  for p in sorted(OUTPUT.rglob("*")) if p.is_file() and p != marker},
    })
    marker.unlink()
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
