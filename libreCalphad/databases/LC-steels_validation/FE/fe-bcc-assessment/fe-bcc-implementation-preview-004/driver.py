"""Detached transfer and all-phase review for the fixed-H-reference Fe BCC candidate."""

import hashlib
import json
from pathlib import Path

import numpy as np
from pycalphad import Database

from libreCalphad.atomic_io import write_xml_atomic
from libreCalphad.databases._implementation_report import save_implementation_report
from libreCalphad.databases.endmember_audit import EndmemberTarget
from libreCalphad.databases.endmember_implementation import (
    EndmemberImplementationPlan, preview_endmember_implementation, verify_implementation_roundtrip,
)
from libreCalphad.fitting.implementation_context import (
    evaluate_endmember_review_context, load_endmember_review_data,
)
from libreCalphad.fitting.persistence import _software_versions
from libreCalphad.fitting.unary_implementation import _differences, _evaluate
from libreCalphad.fitting.unary_trial import _candidate, _export_models, _require_candidate_target


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent / "librecalphad"
SEED = REPO / "libreCalphad/databases/LC-steels-thermo.xml"
REGISTRY = ROOT.parent / "librecalphad-refstates/LCRefstates.json"
DATA = ROOT.parent / "ESPEI-datasets/datasets/1-unary/Fe/non-equilibrium-thermochemical"
CP = ROOT / "fe-bcc-003"
BASE = ROOT / "fe-bcc-baseline-002"
GIBBS = ROOT / "fe-bcc-thermo-004"
PRIOR = ROOT / "fe-bcc-context-002"
OUT = ROOT / "fe-bcc-implementation-preview-004"
TREF = 298.15


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(path):
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["completion_status"] != "complete" or (path / ".incomplete").exists():
        raise ValueError(f"Incomplete input: {path.name}")
    for name, value in manifest["files"].items():
        file = path / name
        if (not file.resolve().is_relative_to(path.resolve()) or file.is_symlink()
            or digest(file.read_bytes()) != value["sha256"]):
            raise ValueError(f"Invalid artifact: {path.name}/{name}")
    return raw


def context_config(basis):
    # The exact phase/endmember and previously declared interphase signs come
    # from the prior verified review. Keep its sign assumptions provisional.
    prior = read(PRIOR / "context-review.json")["configuration"]
    config = {"normalization_basis": basis, "endmembers": prior["endmembers"],
              "comparisons": [c for c in prior["comparisons"] if len(c["dataset_phases"]) > 1
                              and c["dataset_output"] != "DH-BCC_A2-LIQUID"]}
    for phase, key, components in (
        ("BCC_A2", "bcc_fe", ["FE", "VA"]), ("FCC_A1", "fcc_fe", ["FE", "VA"]),
        ("LIQUID", "liquid_fe", ["FE"]), ("GAS", "gas_fe", ["FE"]),
    ):
        for label, prop in (("CPM", "CPM"), ("SM", "SM"), ("DH", "HM"), ("DS", "SM"), ("DG", "GM")):
            incremental = label in ("DH", "DS", "DG")
            terms = [{"endmember": key, "coefficient": 1}]
            if incremental:
                terms.append({"endmember": key, "coefficient": -1, "temperature": TREF})
            config["comparisons"].append({
                "id": f"{key}_{label}", "dataset_output": label, "dataset_phases": [phase],
                "dataset_components": components, "solver_endmember": key, "property": prop,
                "terms": terms, "reference_convention": (
                    f"Same-phase {prop}(T,P)−{prop}(298.15 K,P)."
                    if incremental else "Direct Cp; no reference offset." if label == "CPM"
                    else "Absolute entropy as declared for Fe; no SER correction."
                ),
            })
    config["comparisons"].append({
        "id": "bcc_hultgren_referenced_g", "dataset_output": "GM", "dataset_phases": ["BCC_A2"],
        "dataset_components": ["FE", "VA"], "solver_endmember": "bcc_fe", "property": "GM",
        "terms": [{"endmember": "bcc_fe", "coefficient": 1}],
        "reference_convention": "G(T,P)−H_BCC(298.15 K,P) provisionally, based on Hultgren table identity; the H subtraction is applied explicitly after the generic evaluator.",
    })
    return config


def collect(plan, impact, config):
    combined = None
    for endpoint in config["endmembers"].values():
        target = EndmemberTarget(**endpoint["target"])
        part = load_endmember_review_data(DATA, target=target, symbol_impact=impact,
                                          configuration=config)
        if combined is None:
            combined = part
        else:
            assert part["source_snapshots"] == combined["source_snapshots"]
            combined["scope_phases"] = sorted(set(combined["scope_phases"] + part["scope_phases"]))
            combined["inventory"] = [a if a["in_context"] else b for a, b in
                                     zip(combined["inventory"], part["inventory"], strict=True)]
            combined["observations"] = list({
                (r["source"], r["row_index"]): r
                for r in combined["observations"] + part["observations"]
            }.values())
    combined["target"] = plan.target.to_dict()
    return combined


def contextualize(model, source, output, spec, config, plan, impact):
    data = collect(plan, impact, config)
    assert all(r["in_context"] for r in data["inventory"])
    report = evaluate_endmember_review_context(model, output, data=data,
                                               grid=spec["grid"], pressure=spec["pressure"])
    bcc = next(e for e in report["endmember_effects"] if e["id"] == "bcc_fe")
    anchor = next(r for r in bcc["rows"] if r["output"] == "HM" and r["temperature"] == TREF)
    for row in report["observations"]:
        if row["comparison"] == "bcc_hultgren_referenced_g":
            assert row["reference"] == "Hultgren (1973)" and row["pressure"] == spec["pressure"]
            for label in ("before", "after"):
                row[f"predicted_{label}"] -= anchor[label]
                row[f"residual_{label}"] = row[f"predicted_{label}"] - row["observed"]
            row["change"] = row["predicted_after"] - row["predicted_before"]
    for row in report["by_source"]:
        if row["comparison"] == "bcc_hultgren_referenced_g":
            selected = [r for r in report["observations"] if r["source"] == row["source"]]
            for label in ("before", "after"):
                row[label]["rmse"] = float(np.sqrt(np.mean([r[f"residual_{label}"]**2 for r in selected])))
    for entry in report["inventory"]:
        if entry["status"] == "not_checked_missing_mapping":
            output_id = entry["output"]
            entry["status"] = (
                "not_checked_formation_reference_unresolved" if output_id.endswith("_FORM") else
                "not_checked_BCC_liquid_DH_sign_reference_unresolved" if output_id == "DH-BCC_A2-LIQUID" else
                "not_checked_G_or_H_reference_unresolved" if output_id in ("GM", "HM") else
                "not_checked_missing_mapping"
            )
    report["limitations"].extend([
        "Before means current assessment seed; after means reloaded detached preview. Neither is live-updated.",
        "Hultgren BCC GM uses G(T)−H(298.15 K) on both copies; raw GM is still available in endpoint curves.",
        "Unmapped absolute Gibbs/enthalpy and GAS formation tables are inventoried, not interpreted from labels.",
        "Reused explicitly declared interphase signs are exploratory; BCC→liquid DH remains unmapped.",
        "This preview transfers records from the verified LCRefState-generated corrected stage; it is not a standard unary producer/integration bundle.",
    ])
    report["Cp_source_review"] = source
    return report, data


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    sources = {p: verify(p) for p in (CP, BASE, GIBBS, PRIOR)}
    candidate = _candidate(CP)
    spec = read(GIBBS / "corrected/specification.json")
    _require_candidate_target(candidate, spec)
    offsets = read(GIBBS / "offset-fit.json")
    assert offsets["Cp_candidate_manifest_sha256"] == digest(sources[CP])
    assert read(GIBBS / "manifest.json")["source_manifests"][BASE.name] == digest(sources[BASE])
    config = read(GIBBS / "corrected/models.json")
    fixed = _export_models(candidate, read(GIBBS / "inputs/source-models.json")["BCC_A2"])
    for parameter, delta in (("HM", offsets["delta_H_J_per_mol_Fe"]),
                             ("SM", offsets["delta_S_J_per_mol_Fe_K"])):
        fixed["offset"][parameter][0] += delta
    assert fixed == config and config["xiong"]["p"] == [0.37, "fix"]
    assert abs(offsets["corrected_H298_J_per_mol_Fe"]) < 1e-7
    plan = EndmemberImplementationPlan(
        target=EndmemberTarget("BCC_A2", [["FE"], ["VA"]]), site_ratios=[1, 3],
        parameter_types=["G", "THETA", "BMAGN", "TC"], absent_parameter_types=["NT", "GD"],
        registry_keys=["FE", "FE-BCC_A2"], symbols=["GBCCFE", "GHSERFE"],
        normalization_basis=offsets["basis"], reference_convention=offsets["reference"],
        review_reason="Preview the selected fixed-reference BCC fit in the current assessment with all-phase energy checks.",
    )
    seed_bytes, registry_bytes = SEED.read_bytes(), REGISTRY.read_bytes()
    full, generated = Database(SEED), Database(GIBBS / "corrected/database.xml")
    staged_registry = read(GIBBS / "corrected/plugin/LCRefstates.json")
    assert staged_registry["FE"] == config and staged_registry["FE-BCC_A2"] == "GHSERFE"
    proposed, registry, evidence = preview_endmember_implementation(
        full, generated, plan=plan, registry=json.loads(registry_bytes), generated_registry=staged_registry,
    )
    OUT.mkdir()
    marker = OUT / ".incomplete"
    marker.touch()
    saved = OUT / "inputs"
    saved.mkdir()
    for name, raw in {"assessment-seed.xml": seed_bytes, "assessment-registry.json": registry_bytes,
                      **{p.name+".manifest.json": raw for p, raw in sources.items()}}.items():
        (saved / name).write_bytes(raw)
    (saved / "corrected-source.xml").write_bytes((GIBBS / "corrected/database.xml").read_bytes())
    (saved / "corrected-source-registry.json").write_bytes((GIBBS / "corrected/plugin/LCRefstates.json").read_bytes())
    (saved / "offset-fit.json").write_bytes((GIBBS / "offset-fit.json").read_bytes())
    (OUT / "driver.py").write_bytes(Path(__file__).read_bytes())
    write_xml_atomic(OUT / "preview.xml", proposed)
    write(OUT / "registry-preview.json", registry)
    reloaded = Database(OUT / "preview.xml")
    structure = verify_implementation_roundtrip(proposed, reloaded)
    reference = read(GIBBS / "corrected/evaluation.json")["grid"]
    comparisons = {"saved_stage": reference, "full_seed": _evaluate(full, plan, spec),
                   "full_before_XML": _evaluate(proposed, plan, spec),
                   "full_after_XML": _evaluate(reloaded, plan, spec)}
    differences = _differences(reference, comparisons["full_after_XML"])
    if max(differences.values()) >= 1e-7:
        raise RuntimeError(f"Detached transfer did not reproduce corrected target: {differences}")
    cp_evidence = read(BASE / "baseline.json")["probes"]
    mapping = context_config(offsets["basis"])
    context, inputs = contextualize(full, cp_evidence, reloaded, spec, mapping, plan, evidence["symbol_impact"])
    for name, raw in inputs["source_snapshots"].items():
        path = saved / "datasets" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    evidence.update({"role": "scope_limited_direct_transfer_preview_not_integration_bundle",
                     "full_database_XML_preservation": structure,
                     "saved_corrected_vs_preview_max_absolute_differences": differences,
                     "known_source_boundary_checks": cp_evidence,
                     "source_manifests": {p.name: digest(raw) for p, raw in sources.items()},
                     "context_scope": context["scope_phases"], "context_coverage": context["coverage"],
                     "experimental_rows": len(context["observations"]),
                     "limitations": context["limitations"]})
    write(OUT / "preview-review.json", evidence)
    write(OUT / "context-review.json", context)
    write(OUT / "target-comparison.json", comparisons)
    save_implementation_report(OUT, evidence, comparisons, context)
    if (SEED.read_bytes() != seed_bytes or REGISTRY.read_bytes() != registry_bytes
        or any(verify(path) != raw for path, raw in sources.items())
        or {p.relative_to(DATA).as_posix(): p.read_bytes() for p in DATA.rglob("*.json")}
        != inputs["source_snapshots"]):
        raise RuntimeError("A protected input changed; incomplete preview.")
    write(OUT / "manifest.json", {
        "completion_status": "complete", "assessment_status": "unapproved",
        "role": evidence["role"], "source_manifests": evidence["source_manifests"],
        "software_versions": _software_versions(),
        "files": {p.relative_to(OUT).as_posix(): {"sha256": digest(p.read_bytes())}
                  for p in sorted(OUT.rglob("*")) if p.is_file() and p != marker},
    })
    marker.unlink()
    verify(OUT)
    print(json.dumps(evidence, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
