"""Read reviewed sources and write separately authorized scoped integration copies.

Only explicit paths are read, using the normal trusted XML database loader. No
plugin discovery, generation, acceptance, or live installation. Hash verification
is not authentication. Completed sources are never rewritten.
"""

from copy import deepcopy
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


def _source_proposal(
    baseline, serialized, plan, registry, serialized_registry, tolerance,
):
    """Retain baseline unselected content after an explicit serialization check."""
    from libreCalphad.databases.endmember_implementation import (
        _copy_database, preview_endmember_implementation,
        verify_implementation_roundtrip,
    )
    from libreCalphad.databases.endmember_integration import (
        _canonical, _digest, _equal, _matches, _meaning, _registry_value, _state,
    )

    source = _copy_database(serialized)
    # Unselected dependencies must retain the baseline definition, including any
    # coefficient spelling rounded by the source XML writer. Whole-database
    # verification below must pass BEFORE this normalized source is returned.
    for name, value in baseline.symbols.items():
        if name not in plan.symbols and name in source.symbols:
            source.symbols[name] = deepcopy(value)
    intended, intended_registry, _ = preview_endmember_implementation(
        baseline, source, plan=plan, registry=registry,
        generated_registry=serialized_registry,
    )
    preservation = verify_implementation_roundtrip(
        intended, serialized, relative_tolerance=tolerance,
    )
    if not _equal(_registry_value(intended_registry),
                  _registry_value(serialized_registry)):
        raise ValueError("Source serialization cannot normalize registry edits.")
    expected = _state(intended, intended_registry)
    stored = _state(serialized, serialized_registry)

    def groups(state):
        result = {}
        for row in state["parameters"]:
            if _matches(row, plan) and row["parameter_type"] in plan.parameter_types:
                continue
            result.setdefault(_canonical(row["metadata"]), []).append(row)
        return result

    expected_groups, stored_groups = groups(expected), groups(stored)
    evidence = {
        "relative_tolerance": tolerance, "absolute_tolerance": 0,
        "preservation": preservation,
        "scope": "Unselected database serialization only; baseline values retained",
        "normalized_symbols": {
            name: {"intended": expected["symbols"][name],
                   "serialized": stored["symbols"][name]}
            for name in expected["symbols"] if name not in plan.symbols and
            not _equal(expected["symbols"][name], stored["symbols"][name])
        },
        "normalized_parameter_groups": [
            {"intended": rows, "serialized": stored_groups[key]}
            for key, rows in sorted(expected_groups.items())
            if not _equal(rows, stored_groups[key])
        ],
        "intended_proposed_sha256": _digest(_meaning(expected)),
        "serialized_proposed_sha256": _digest(_meaning(stored)),
    }
    return intended, evidence


def load_endmember_change_set(
    bundle_directory: str | Path, *, trusted_inputs: bool = False,
    review_phases: list | tuple = (),
    review_registry_keys: list | tuple = (),
    source_xml_relative_tolerance: float = 0,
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
    from libreCalphad.databases.endmember_runtime_audit import (
        _effective_relative_tolerance,
    )

    source_tolerance = _effective_relative_tolerance(
        "representation_normalized", source_xml_relative_tolerance,
    )
    normalization = None
    if source_tolerance:
        recorded = evidence.get("full_database_XML_preservation", {})
        if (not isinstance(recorded, dict) or recorded.get("status") != "passed" or
            recorded.get("comparison") != "representation_normalized" or
            recorded.get("absolute_tolerance") != 0 or
            source_tolerance > _effective_relative_tolerance(
                "representation_normalized", recorded.get("relative_tolerance"),
            )):
            raise ValueError("Source XML tolerance exceeds its recorded check.")
        proposed, normalization = _source_proposal(
            baseline, proposed, plan, baseline_registry, proposed_registry,
            source_tolerance,
        )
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
    if normalization is not None:
        result["source"]["XML_serialization_normalization"] = normalization
    # Fail if files were edited/added/removed while constructing the snapshot.
    _, final_manifest, final_raw = _verified_bundle(bundle_directory)
    if final_manifest != manifest_bytes or final_raw != raw:
        raise RuntimeError("Source bundle changed while constructing the change set.")
    return _change_set(result)


def _current_file_bytes(database, registry_file, expected_database, expected_registry):
    paths = {"database": Path(database), "registry": Path(registry_file)}
    if any(p.is_symlink() or not p.is_file() for p in paths.values()):
        raise ValueError("Current database/registry must be explicit nonsymlink files.")
    raw = {name: p.read_bytes() for name, p in paths.items()}
    if (_sha256(raw["database"]) != expected_database or
        _sha256(raw["registry"]) != expected_registry):
        raise ValueError("Current input file hashes changed; recheck the destination.")
    return raw


def apply_endmember_integration_files(
    change_set: EndmemberChangeSet, *, source_bundle: str | Path,
    current_database: str | Path, current_registry_file: str | Path,
    output_directory: str | Path, authorized_change_set_sha256: str,
    expected_database_sha256: str, expected_registry_sha256: str,
    application_reason: str, trusted_inputs: bool = False,
    acknowledge_shared_symbols: bool = False, acknowledge_nonconverged: bool = False,
    xml_relative_tolerance: float = 1e-8,
) -> dict:
    """Apply into NEW coordinated output files, reusing the existing review.

    Rebuild and verify the exact source change set; bind authorization to its hash
    and both current input file hashes. Recheck bytes before completion. Never
    overwrite inputs/existing destinations, rerun science, or create a second
    scientific report. Failures after directory creation retain partial evidence
    with .incomplete and no completion manifest. Source previews remain previews.
    """
    if trusted_inputs is not True:
        raise ValueError("Explicit trusted XML/registry input acknowledgment required.")
    if not isinstance(change_set, EndmemberChangeSet):
        raise TypeError("change_set must be an EndmemberChangeSet.")
    data = change_set.to_dict()
    if authorized_change_set_sha256 != data["sha256"]:
        raise ValueError("Application authorization must match the change-set hash.")
    if data["source"]["integrity"] != "hash_verified_bundle":
        raise ValueError("File application requires a hash-verified source bundle.")
    output = Path(output_directory)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Application output must be new with an existing parent.")
    if output.resolve().is_relative_to(Path(source_bundle).resolve()):
        raise ValueError("Application outputs cannot be inside the source bundle.")
    fresh = load_endmember_change_set(
        source_bundle, trusted_inputs=True,
        review_phases=data["review_scope"]["phases"],
        review_registry_keys=data["review_scope"]["registry_keys"],
        source_xml_relative_tolerance=data["source"].get(
            "XML_serialization_normalization", {},
        ).get("relative_tolerance", 0),
    )
    if fresh.to_dict() != data:
        raise ValueError("Source bundle no longer matches the authorized change set.")
    _, manifest_bytes, source_raw = _verified_bundle(source_bundle)
    if (_sha256(manifest_bytes) != data["source"]["manifest_sha256"] or
        {n: _sha256(b) for n, b in source_raw.items()} !=
        data["source"]["artifact_hashes"]):
        raise ValueError("Source bundle changed before application.")
    raw = _current_file_bytes(
        current_database, current_registry_file,
        expected_database_sha256, expected_registry_sha256,
    )
    from pycalphad import Database
    from libreCalphad.atomic_io import write_json_atomic, write_xml_atomic
    from libreCalphad.databases.endmember_implementation import (
        verify_implementation_roundtrip,
    )
    from libreCalphad.databases.endmember_integration import (
        _digest, _equal, _meaning, _registry_value, _state,
        apply_endmember_integration,
    )
    from libreCalphad.databases.endmember_runtime_audit import (
        _effective_relative_tolerance,
    )

    tolerance = _effective_relative_tolerance("representation_normalized",
                                             xml_relative_tolerance)
    current = Database.from_string(raw["database"].decode(), fmt="xml")
    current_registry = _strict_json(raw["registry"], model_bounds=True)
    preview = data["source"]["mode"] == "hypothetical_preview"
    database_name = "preview.xml" if preview else "database.xml"
    registry_name = "registry-preview.json" if preview else "LCRefstates.json"
    proposed = Database.from_string(source_raw[database_name].decode(), fmt="xml")
    proposed_registry = _strict_json(source_raw[registry_name], model_bounds=True)
    normalization = data["source"].get("XML_serialization_normalization")
    if normalization is not None:
        baseline = Database.from_string(source_raw["inputs/full-seed.xml"].decode(),
                                        fmt="xml")
        baseline_registry = _strict_json(source_raw["inputs/LCRefstates.json"],
                                         model_bounds=True)
        scope = EndmemberImplementationPlan(**{
            **data["plan"], "target": EndmemberTarget(**data["plan"]["target"]),
        })
        proposed, check = _source_proposal(
            baseline, proposed, scope, baseline_registry, proposed_registry,
            normalization["relative_tolerance"],
        )
        if check != normalization:
            raise ValueError("Source XML normalization changed before application.")
    result, registry, evidence = apply_endmember_integration(
        change_set, current, proposed, current_registry=current_registry,
        proposed_registry=proposed_registry,
        authorized_change_set_sha256=authorized_change_set_sha256,
        expected_current_sha256=_digest(_meaning(_state(current, current_registry))),
        application_reason=application_reason,
        acknowledge_shared_symbols=acknowledge_shared_symbols,
        acknowledge_nonconverged=acknowledge_nonconverged,
    )
    output.mkdir()
    marker = output / ".incomplete"
    marker.write_text("Incomplete scoped application; no live installation.\n")
    inputs = output / "inputs"
    inputs.mkdir()
    (inputs / "current.xml").write_bytes(raw["database"])
    (inputs / "LCRefstates.json").write_bytes(raw["registry"])
    (output / "source-manifest.json").write_bytes(manifest_bytes)
    write_json_atomic(output / "change-set.json", data, indent=2, allow_nan=False)
    evidence.update({
        "output_database": database_name, "output_registry": registry_name,
        "input_file_hashes": {name: _sha256(value) for name, value in raw.items()},
        "XML_preservation": {"status": "not_checked"},
        "registry_preservation": "not_checked",
    })
    write_json_atomic(output / "application.json", evidence, indent=2, allow_nan=False)
    write_xml_atomic(output / database_name, result)
    # Model registry artifacts retain permitted numeric infinite temp_bounds;
    # only report evidence encodes those endpoints as strict-JSON tags.
    write_json_atomic(output / registry_name, registry, indent=2, allow_nan=True)
    reloaded = Database(output / database_name)
    roundtrip = verify_implementation_roundtrip(
        result, reloaded, relative_tolerance=tolerance,
    )
    loaded_registry = _strict_json((output / registry_name).read_bytes(),
                                   model_bounds=True)
    if not _equal(_registry_value(registry), _registry_value(loaded_registry)):
        raise ValueError("Registry content changed during serialization.")
    evidence.update({
        "XML_preservation": roundtrip,
        "serialized_result_sha256": _digest(_meaning(
            _state(reloaded, loaded_registry),
        )),
        "registry_preservation": "passed",
    })
    write_json_atomic(output / "application.json", evidence, indent=2, allow_nan=False)
    if _current_file_bytes(
        current_database, current_registry_file,
        expected_database_sha256, expected_registry_sha256,
    ) != raw:
        raise RuntimeError("Current input bytes changed during application.")
    _, final_manifest, final_raw = _verified_bundle(source_bundle)
    if final_manifest != manifest_bytes or final_raw != source_raw:
        raise RuntimeError("Source bundle changed during application.")
    manifest = {
        "schema_version": "1.0", "completion_status": "complete",
        "assessment_status": "unapproved", "mode": evidence["mode"],
        "installation_status": "not_performed",
        "authorized_change_set_sha256": data["sha256"],
        "files": {p.relative_to(output).as_posix(): {"sha256": _sha256(p.read_bytes())}
                  for p in sorted(output.rglob("*")) if p.is_file() and p != marker},
    }
    write_json_atomic(output / "manifest.json", manifest, indent=2, allow_nan=False)
    marker.unlink()
    return evidence
