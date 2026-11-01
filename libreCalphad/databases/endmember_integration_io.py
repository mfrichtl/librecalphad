"""Read complete implementation-review bundles into integration change sets.

Only explicit paths are read, using the normal trusted XML database loader. No
plugin discovery, writes, generation, acceptance, or installation. Hash verification
is not authentication.
"""

import hashlib
from pathlib import Path
import re

from libreCalphad.databases.endmember_audit import EndmemberTarget
from libreCalphad.databases.endmember_implementation import EndmemberImplementationPlan
from libreCalphad.databases.endmember_integration import (
    EndmemberChangeSet, _change_set, _strict_json, build_endmember_change_set,
)


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _verified_bundle(directory):
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Bundle must be an explicit nonsymlink directory.")
    if (root / ".incomplete").exists() or (root / ".incomplete").is_symlink():
        raise ValueError("Incomplete bundle cannot define a change set.")
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("Bundle manifest symlinks are refused.")
    manifest_bytes = manifest_path.read_bytes()
    manifest = _strict_json(manifest_bytes)
    if (not isinstance(manifest, dict) or
        manifest.get("completion_status") != "complete"):
        raise ValueError("A complete bundle manifest is required.")
    if manifest.get("assessment_status") != "unapproved":
        raise ValueError("Bundle completion must not imply assessment approval.")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Nonempty bundle artifact hashes required.")
    raw = {}
    for name, evidence in files.items():
        path = Path(name)
        if (not name or path.is_absolute() or ".." in path.parts or
            path.as_posix() != name or name in ("manifest.json", ".incomplete")):
            raise ValueError(f"Unsafe bundle artifact path {name!r}.")
        artifact = root / path
        if (artifact.is_symlink() or
            not artifact.resolve().is_relative_to(root.resolve())
            or any(p.is_symlink() for p in artifact.parents if p != root
                   and root in p.parents) or not artifact.is_file()):
            raise ValueError(f"Unsafe/missing bundle artifact {name!r}.")
        if (not isinstance(evidence, dict) or
            not isinstance(evidence.get("sha256"), str) or
            re.fullmatch(r"[0-9a-f]{64}", evidence["sha256"]) is None):
            raise ValueError(f"Invalid artifact hash for {name!r}.")
        data = artifact.read_bytes()
        if _sha256(data) != evidence["sha256"]:
            raise ValueError(f"Bundle artifact hash mismatch: {name}")
        raw[name] = data
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Bundle symlinks are refused, including unlisted paths.")
        if path.is_file() and path != manifest_path:
            actual.add(path.relative_to(root).as_posix())
    if actual != raw.keys():
        raise ValueError("Bundle contains unlisted/missing artifacts.")
    return manifest, manifest_bytes, raw


def load_endmember_change_set(
    bundle_directory: str | Path, *, trusted_inputs: bool = False,
    review_phases: list | tuple = (),
    review_registry_keys: list | tuple = (),
) -> EndmemberChangeSet:
    """Hash-verify a full implementation bundle and capture a scoped proposal.

    Supports the existing hypothetical_preview/implementation_review layout, not
    candidate/trial bundles or arbitrary database directories. XML inputs must be
    trusted: the normal database loader parses their symbolic content. Diagnostics
    are retained as evidence, never interpreted as acceptance. Explicit additional
    comparator phases/registry keys extend structural review-freshness coverage.
    """
    if trusted_inputs is not True:
        raise ValueError("Explicit trusted XML/registry input acknowledgment required.")
    manifest, manifest_bytes, raw = _verified_bundle(bundle_directory)
    mode = manifest.get("mode")
    if mode not in ("hypothetical_preview", "implementation_review"):
        raise ValueError("Explicit implementation-review/preview bundle mode required.")
    database = "preview.xml" if mode == "hypothetical_preview" else "database.xml"
    registry = ("registry-preview.json" if mode == "hypothetical_preview"
                else "LCRefstates.json")
    required = {"implementation.json", "plan.json", "inputs/full-seed.xml",
                "inputs/LCRefstates.json", database, registry}
    if not required <= raw.keys():
        raise ValueError("Missing required coordinated integration input artifacts.")
    evidence = _strict_json(raw["implementation.json"])
    declaration = _strict_json(raw["plan.json"])
    if not isinstance(evidence, dict) or evidence.get("plan") != declaration:
        raise ValueError("Implementation and source plan disagree.")
    if (evidence.get("mode") != mode or
        evidence.get("assessment_status") != "unapproved" or
        evidence.get("output_database") != database or
        evidence.get("output_registry") != registry):
        raise ValueError("Implementation mode/status/output roles disagree.")
    hashes = evidence.get("input_hashes", {})
    if not isinstance(hashes, dict) or any(
        hashes.get(key) != _sha256(raw["inputs/" + key])
        for key in ("full-seed.xml", "LCRefstates.json")
    ):
        raise ValueError("Baseline input hash roles disagree.")
    if not isinstance(declaration, dict):
        raise ValueError("Source plan must be an object.")
    plan = EndmemberImplementationPlan(**{
        **declaration, "target": EndmemberTarget(**declaration["target"]),
    })
    # XML is the declared database format. Neither symbolic expression evidence
    # nor registry strings are evaluated or used to discover reference plugins.
    from pycalphad import Database

    baseline = Database.from_string(raw["inputs/full-seed.xml"].decode(), fmt="xml")
    proposed = Database.from_string(raw[database].decode(), fmt="xml")
    # Existing registry artifacts may contain numeric infinite temp_bounds.
    # build_endmember_change_set validates and encodes only those allowed bounds.
    baseline_registry = _strict_json(raw["inputs/LCRefstates.json"], model_bounds=True)
    proposed_registry = _strict_json(raw[registry], model_bounds=True)
    findings = [{"kind": "source_implementation", "evidence": evidence}]
    for name in ("inputs/candidate.json", "inputs/trial.json"):
        if name in raw:
            findings.append({"kind": "source_artifact", "artifact": name,
                             "evidence": _strict_json(raw[name])})
    if "context-review.json" in raw:
        context = _strict_json(raw["context-review.json"])
        if not isinstance(context, dict):
            raise ValueError("Source context review must be an object.")
        findings.append({"kind": "source_context", "evidence": {
            key: context[key] for key in (
                "configuration", "coverage", "by_source", "limitations",
                "consumer_coverage", "inventory",
            ) if key in context
        }})
    result = build_endmember_change_set(
        baseline, proposed, plan=plan, baseline_registry=baseline_registry,
        proposed_registry=proposed_registry, source_id=Path(bundle_directory).name,
        source_mode=mode, review_findings=findings,
        limitations=evidence.get("source_not_checked", []),
        review_phases=review_phases, review_registry_keys=review_registry_keys,
    ).to_dict()
    result["source"].update({
        "integrity": "hash_verified_bundle", "manifest_sha256": _sha256(manifest_bytes),
        "artifact_hashes": {name: _sha256(data) for name, data in sorted(raw.items())},
        "software_versions": manifest.get("software_versions", {}),
    })
    # Fail if files were edited/added/removed while constructing the snapshot.
    _, final_manifest, final_raw = _verified_bundle(bundle_directory)
    if final_manifest != manifest_bytes or final_raw != raw:
        raise RuntimeError("Source bundle changed while constructing the change set.")
    return _change_set(result)
