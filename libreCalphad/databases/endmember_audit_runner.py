"""Explicit audit-plan orchestration and file I/O, separate from comparisons.

No plugin discovery, refitting, database generation, or assessment writes. Runtime
tables and registered builders/parsers are caller-supplied, never imported from
configuration strings. File reports require a new, separate output directory.
"""

from collections.abc import Callable, Mapping
import hashlib
from importlib import metadata
import inspect
import json
from pathlib import Path
import platform

from libreCalphad.atomic_io import write_json_atomic
from libreCalphad.databases.endmember_audit import (
    AuditCheck, EndmemberTarget, _json_snapshot, _require_text,
    audit_endmember_export,
)
from libreCalphad.databases.endmember_audit_values import _model_snapshot
from libreCalphad.databases.endmember_native_audit import (
    compare_native_magnetic_p, compare_native_parameter, compare_native_phase_hint,
)
from libreCalphad.databases.endmember_registry_audit import (
    compare_registry_alias, compare_registry_model, compare_registry_parameter,
)
from libreCalphad.databases.endmember_runtime_audit import compare_runtime_reference


_ADAPTERS = {
    "registry_model": (compare_registry_model, ("fit", "registry")),
    "registry_parameter": (compare_registry_parameter, ("fit", "registry")),
    "registry_alias": (compare_registry_alias, ("registry",)),
    "runtime_reference": (compare_runtime_reference, ("registry", "runtime")),
    "native_parameter": (compare_native_parameter, ("fit", "seed")),
    "native_magnetic_p": (compare_native_magnetic_p, ("fit", "seed")),
    "native_phase_hint": (compare_native_phase_hint, ("seed",)),
}
_INPUTS = ("fitted_parameters", "registry", "seed")


def _fields(value, required, optional=(), *, location):
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object.")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(
            f"{location}: missing fields {sorted(missing)}; "
            f"unknown fields {sorted(extra)}."
        )


def _registered(name, registry, label):
    if name is None:
        return None
    _require_text(name, label)
    if name not in registry or not callable(registry[name]):
        raise ValueError(f"Unknown or noncallable registered {label}: {name!r}.")
    return registry[name]


def _tuple_key(value):
    if isinstance(value, list):
        return tuple(_tuple_key(item) for item in value)
    return value


def _prepare(config, builders, parsers):
    for name, mapping in (("builders", builders), ("parsers", parsers)):
        if not isinstance(mapping, Mapping):
            raise TypeError(f"{name} must be a mapping of registered callback names.")
    config = _json_snapshot(config, "audit configuration")
    _fields(
        config, ("schema_version", "inputs", "targets", "checks"), ("provenance",),
        location="audit configuration",
    )
    if config["schema_version"] != "1.0":
        raise ValueError("Audit configuration schema_version must be '1.0'.")
    _fields(config["inputs"], _INPUTS, location="inputs")
    for role, path in config["inputs"].items():
        if path is not None:
            _require_text(path, f"inputs.{role}")
    if (
        not isinstance(config["targets"], list)
        or not isinstance(config["checks"], list)
    ):
        raise ValueError("targets and checks must be explicit lists.")
    if not isinstance(config.get("provenance", {}), dict):
        raise ValueError("provenance must be an object.")
    targets = {}
    for spec in config["targets"]:
        _fields(
            spec, ("id", "phase", "constituent_array", "fit_path"), location="target"
        )
        _require_text(spec["id"], "target id")
        if spec["id"] in targets:
            raise ValueError(f"Duplicate target id: {spec['id']!r}.")
        if not isinstance(spec["fit_path"], list):
            raise ValueError("fit_path must be an explicit list of dictionary keys.")
        for key in spec["fit_path"]:
            _require_text(key, "fit_path key")
        targets[spec["id"]] = (
            EndmemberTarget(spec["phase"], spec["constituent_array"]), spec["fit_path"]
        )
    prepared = []
    for spec in config["checks"]:
        _fields(spec, ("check_id", "target", "kind", "options"), location="check")
        _require_text(spec["target"], "check target id")
        _require_text(spec["kind"], "check kind")
        if spec["target"] not in targets:
            raise ValueError(f"Unknown target id: {spec['target']!r}.")
        target, fit_path = targets[spec["target"]]
        check = AuditCheck(spec["check_id"], target)
        if not isinstance(spec["options"], dict):
            raise ValueError("check options must be an object.")
        options = dict(spec["options"])
        kind = spec["kind"]
        if kind == "not_checked":
            if options:
                raise ValueError("not_checked placeholders must have empty options.")
            prepared.append((check, fit_path, None, (), {}))
            continue
        if kind not in _ADAPTERS:
            raise ValueError(f"Unknown check kind: {kind!r}.")
        if "build_expected" in options or "parse_expression" in options:
            raise ValueError(
                "Use registered builder/parser names, not callback options."
            )
        if kind == "runtime_reference":
            if "builder" not in options:
                raise ValueError(
                    "runtime_reference requires an explicit builder name or null."
                )
            options["build_expected"] = _registered(
                options.pop("builder"), builders, "builder"
            )
            if "runtime_key" in options:
                options["runtime_key"] = _tuple_key(options["runtime_key"])
        if kind == "native_parameter":
            options["parse_expression"] = _registered(
                options.pop("parser", None), parsers, "parser"
            )
            if "forbidden_parameter_types" in options:
                forbidden = options["forbidden_parameter_types"]
                if not isinstance(forbidden, list):
                    raise ValueError("forbidden_parameter_types must be a JSON list.")
                options["forbidden_parameter_types"] = tuple(forbidden)
        adapter, dependencies = _ADAPTERS[kind]
        try:
            inspect.signature(adapter).bind(
                check, *(None for _ in dependencies), **options
            )
        except TypeError as exc:
            raise ValueError(f"Invalid options for {check.check_id!r}: {exc}") from exc
        prepared.append((check, fit_path, adapter, dependencies, options))
    # Reject duplicate scope before invoking any caller callback or scientific code.
    audit_endmember_export([item[0] for item in prepared])
    return config, prepared


def _select_fit(artifact, path):
    value = artifact
    for key in path:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("fit_path traverses a non-dictionary fitted value.")
        if key not in value:
            return None
        value = value[key]
    if value is not None and not isinstance(value, Mapping):
        raise ValueError("fit_path must select an endmember model dictionary.")
    return value


def run_endmember_audit(
    config: dict,
    *,
    fitted_parameters=None,
    registry=None,
    seed=None,
    runtime_tables: Mapping | None = None,
    builders: Mapping[str, Callable] | None = None,
    parsers: Mapping[str, Callable] | None = None,
    provenance: Mapping | None = None,
) -> dict:
    """Run only explicitly planned adapter checks on supplied in-memory inputs.

    The versioned config declares target identities, fit dictionary paths, and
    check options. inputs are descriptive here; only the file runner loads them.
    No FE conventions or callback/plugin imports are inferred. Unknown plan fields
    and misspelled adapter options raise errors instead of silently losing scope.
    """
    _, prepared = _prepare(
        config, {} if builders is None else builders, {} if parsers is None else parsers
    )
    if runtime_tables is not None and not isinstance(runtime_tables, Mapping):
        raise TypeError("runtime_tables must be a mapping of labels to loaded tables.")
    for name, table in (runtime_tables or {}).items():
        _require_text(name, "runtime table label")
        if table is not None and not isinstance(table, Mapping):
            raise TypeError("Each runtime table must be a loaded mapping or None.")
    findings = []
    for check, path, adapter, dependencies, options in prepared:
        if adapter is None:
            continue
        inputs = {"registry": registry, "seed": seed}
        if "fit" in dependencies:
            inputs["fit"] = _select_fit(fitted_parameters, path)
        if "runtime" in dependencies:
            inputs["runtime"] = (runtime_tables or {}).get(options["runtime_name"])
        findings.append(adapter(
            check, *(inputs[name] for name in dependencies), **options
        ))
    return audit_endmember_export(
        [item[0] for item in prepared], findings, provenance=provenance
    )


def _strict_json(data, role, *, model_input=False):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key in {role}: {key!r}.")
            result[key] = value
        return result
    snapshot = _model_snapshot if model_input else _json_snapshot
    return snapshot(
        json.loads(data.decode("utf-8"), object_pairs_hook=pairs), role
    )


def _read(path, role):
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configured {role} file does not exist.") from exc
    return data, {"supplied": True, "sha256": hashlib.sha256(data).hexdigest()}


def _versions():
    versions = {"python": platform.python_version()}
    for package in (
        "libreCalphad", "pycalphad", "pycalphad-xml", "ESPEI", "sympy",
        "symengine", "numpy", "espei_refstate_lcrefstate",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def run_endmember_audit_files(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    runtime_tables: Mapping | None = None,
    builders: Mapping[str, Callable] | None = None,
    parsers: Mapping[str, Callable] | None = None,
    validate_config: Callable[[dict], None] | None = None,
    driver_name: str = "endmember_audit_runner",
) -> dict:
    """Load explicit config-relative inputs and write audit.json in a new directory.

    Null input paths mean unavailable; named missing files are errors. Hashes
    describe the exact bytes parsed, including seed TDB/XML text. Provenance
    records logical roles and versions, not automatic absolute filesystem paths.
    Fit/registry temp_bounds endpoints may be numeric infinities; other numbers
    and configuration/report payloads remain finite. Runtime tables must already
    be loaded by the caller; no discovery is done.
    """
    config_path = Path(config_path).resolve()
    output_dir = Path(output_dir).resolve()
    data, config_source = _read(config_path, "configuration")
    config, _ = _prepare(
        _strict_json(data, "configuration"),
        {} if builders is None else builders, {} if parsers is None else parsers,
    )
    if validate_config is not None:
        validate_config(config)
    paths = {
        role: None if name is None else (config_path.parent / name).resolve()
        for role, name in config["inputs"].items()
    }
    if output_dir.exists():
        raise FileExistsError(
            "Audit output directory must be new; nothing was overwritten."
        )
    input_dirs = {config_path.parent}
    input_dirs.update(path.parent for path in paths.values() if path is not None)
    if output_dir in input_dirs:
        raise ValueError(
            "Audit output must be separate from configuration/input directories."
        )
    inputs = {}
    sources = {}
    for role, path in paths.items():
        if path is None:
            inputs[role] = None
            sources[role] = {"supplied": False}
            continue
        raw, sources[role] = _read(path, role)
        if role == "seed":
            fmt = path.suffix.lower().lstrip(".")
            if fmt not in ("tdb", "xml"):
                raise ValueError("The seed input must have a .tdb or .xml extension.")
            from pycalphad import Database
            inputs[role] = Database.from_string(raw.decode("utf-8"), fmt=fmt)
            sources[role]["format"] = fmt
        else:
            inputs[role] = _strict_json(raw, role, model_input=True)
            if not isinstance(inputs[role], dict):
                raise ValueError(f"{role} must contain a JSON object.")
    if runtime_tables is not None and not isinstance(runtime_tables, Mapping):
        raise TypeError("runtime_tables must be a mapping of labels to loaded tables.")
    provenance = {
        "driver": driver_name, "configuration": config_source,
        "sources": sources, "versions": _versions(),
        "runtime_tables_supplied": sorted((runtime_tables or {}).keys()),
        "plan": {"targets": config["targets"], "checks": config["checks"]},
        "declared": config.get("provenance", {}),
    }
    report = run_endmember_audit(
        config, fitted_parameters=inputs["fitted_parameters"],
        registry=inputs["registry"], seed=inputs["seed"],
        runtime_tables=runtime_tables, builders=builders, parsers=parsers,
        provenance=provenance,
    )
    # Complete validation before reserving output; never replace prior reports.
    json.dumps(report, allow_nan=False)
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError("Audit output directory must be new.") from exc
    write_json_atomic(output_dir / "audit.json", report, indent=2, allow_nan=False)
    return report
