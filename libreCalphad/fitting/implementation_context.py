"""Read-only experimental context and shared-reference impact comparisons.

Dataset selection follows phase membership; thermodynamic meanings never follow
output spelling. Explicit endmember/linear-comparison mappings are caller inputs.
No fitting, offsets, plugins, acceptance, or promotion occur here.
"""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from libreCalphad.databases.endmember_audit import EndmemberTarget, _require_text
from libreCalphad.fitting.thermochemical import _number


PROPERTIES = ("CPM", "GM", "HM", "SM")


def _configuration(configuration):
    config = deepcopy(configuration)
    if not isinstance(config, dict):
        raise ValueError("Context configuration must be an object.")
    if set(config) - {"normalization_basis", "endmembers", "comparisons"}:
        raise ValueError("Unknown context configuration fields refused.")
    _require_text(config.get("normalization_basis"), "normalization_basis")
    endpoints = config.get("endmembers", {})
    comparisons = config.get("comparisons", [])
    if not isinstance(endpoints, dict) or not isinstance(comparisons, list):
        raise ValueError("Context endmembers/comparisons must be an object/list.")
    for name, entry in endpoints.items():
        _require_text(name, "endmember ID")
        if not isinstance(entry, dict) or set(entry) - {
            "target", "site_ratios", "components",
        }:
            raise ValueError("Endmember maps require target/site_ratios/components.")
        target = EndmemberTarget(**entry["target"])
        entry["target"] = target.to_dict()
        ratios = entry.get("site_ratios")
        components = entry.get("components")
        if (not isinstance(ratios, list) or len(ratios) != len(target.constituent_array)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                   for v in ratios)):
            raise ValueError(f"{name}: explicit positive finite site ratios required.")
        if not isinstance(components, list) or not components:
            raise ValueError(f"{name}: explicit components required.")
        for value in components:
            _require_text(value, "component")
        if len(set(components)) != len(components):
            raise ValueError(f"{name}: duplicate components refused.")
    ids, selectors = set(), set()
    for comparison in comparisons:
        if not isinstance(comparison, dict) or set(comparison) - {
            "id", "dataset_output", "dataset_phases", "dataset_components",
            "solver_endmember", "property", "terms", "reference_convention",
        }:
            raise ValueError("Unknown comparison configuration fields refused.")
        identifier = comparison.get("id")
        _require_text(identifier, "comparison ID")
        _require_text(comparison.get("reference_convention"), "reference_convention")
        _require_text(comparison.get("dataset_output"), "dataset_output")
        phases, components = comparison.get("dataset_phases"), comparison.get(
            "dataset_components"
        )
        if (not isinstance(phases, list) or not phases or
            not isinstance(components, list) or not components):
            raise ValueError("Explicit dataset phase/component sequences required.")
        for name in phases + components:
            _require_text(name, "dataset phase/component")
        selector = (tuple(phases), tuple(components), comparison["dataset_output"])
        if identifier in ids or selector in selectors:
            raise ValueError("Duplicate comparison IDs/selectors refused.")
        ids.add(identifier)
        selectors.add(selector)
        if comparison.get("property") not in PROPERTIES:
            raise ValueError("Comparison property must be CPM/GM/HM/SM.")
        if comparison.get("solver_endmember") not in endpoints:
            raise ValueError("Explicit solver_endmember mapping required.")
        solver_phase = endpoints[comparison["solver_endmember"]]["target"]["phase"]
        if solver_phase not in phases:
            raise ValueError("Solver endmember must belong to the dataset phases.")
        terms = comparison.get("terms")
        if not isinstance(terms, list) or not terms:
            raise ValueError("Nonempty explicit comparison terms required.")
        for term in terms:
            if not isinstance(term, dict) or set(term) - {
                "endmember", "coefficient", "temperature",
            }:
                raise ValueError("Unknown comparison term fields refused.")
            if term.get("endmember") not in endpoints:
                raise ValueError("Every comparison term needs a mapped endmember.")
            if endpoints[term["endmember"]]["target"]["phase"] not in phases:
                raise ValueError("Term phase must be declared in dataset_phases.")
            value = term.get("coefficient")
            if (type(value) not in (int, float) or not math.isfinite(value)
                or value == 0):
                raise ValueError("Finite nonzero comparison coefficients required.")
            if "temperature" in term:
                value = term["temperature"]
                if (type(value) not in (int, float) or not math.isfinite(value)
                    or value <= 0):
                    raise ValueError("Reference T must be positive and finite.")
    # Report configuration is finite JSON; no scientific objects or executable
    # expressions/parsers are accepted through this mapping interface.
    return json.loads(json.dumps(config, allow_nan=False))


def load_endmember_review_data(
    directory: str | Path, *, target: EndmemberTarget, symbol_impact: dict,
    configuration: dict,
) -> dict:
    """Inventory all supplied data involving selected or shared-consumer phases.

    Only exact explicitly mapped selectors are interpreted. Unmapped/unsupported
    tables remain not_checked, including formation outputs. Source snapshots and
    hashes are retained; disabled payloads are not validated or evaluated.
    """
    config = _configuration(configuration)
    if not isinstance(target, EndmemberTarget):
        raise TypeError("target must be an EndmemberTarget.")
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("An existing explicit context dataset directory is required.")
    consumers = symbol_impact.get("parameter_consumers", [])
    affected = {row["phase"] for row in consumers}
    scope = {target.phase} | affected
    comparisons = config.get("comparisons", [])
    inventory, observations, snapshots = [], [], {}
    for path in sorted(root.rglob("*.json")):
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Context source symlinks/path escapes are refused.")
        raw = path.read_bytes()
        name = path.relative_to(root).as_posix()
        snapshots[name] = raw
        data = json.loads(raw)
        entry = {"source": name, "sha256": hashlib.sha256(raw).hexdigest(),
                 "status": "outside_context", "point_count": None}
        if not isinstance(data, dict):
            inventory.append(entry)
            continue
        phases = data.get("phases", [])
        entry.update(output=data.get("output"), phases=phases,
                     reference=data.get("reference"))
        relevant = isinstance(phases, list) and any(phase in scope for phase in phases)
        entry["in_context"] = relevant
        if not relevant:
            inventory.append(entry)
            continue
        if type(data.get("disabled", False)) is not bool:
            raise ValueError(f"{name}: disabled must be boolean.")
        if data.get("disabled", False):
            entry["status"] = "disabled"
            inventory.append(entry)
            continue
        mapping = next((c for c in comparisons
                        if c["dataset_phases"] == phases
                        and c["dataset_components"] == data.get("components")
                        and c["dataset_output"] == data.get("output")), None)
        if mapping is None:
            entry["status"] = "not_checked_missing_mapping"
            inventory.append(entry)
            continue
        solver = data.get("solver", {})
        endpoint = config["endmembers"][mapping["solver_endmember"]]
        expected = [row[0] for row in endpoint["target"]["constituent_array"]]
        ratios = (solver.get("sublattice_site_ratios")
                  if isinstance(solver, dict) else None)
        if not isinstance(ratios, list):
            raise ValueError(f"{name}: numeric site ratio list required.")
        ratios = [_number(v, f"{name} site ratio") for v in ratios]
        if (not isinstance(solver, dict) or solver.get("mode") != "manual" or
            solver.get("sublattice_configurations") != [expected] or
            ratios != endpoint["site_ratios"]):
            raise ValueError(f"{name}: solver does not match the declared endpoint.")
        _require_text(data.get("reference"), f"{name} reference")
        conditions = data.get("conditions", {})
        if not isinstance(conditions, dict):
            raise ValueError(f"{name}: conditions object required.")
        ts, ps = conditions.get("T"), conditions.get("P")
        ts = ts if isinstance(ts, list) else [ts]
        ps = ps if isinstance(ps, list) else [ps]
        if len(ps) != 1 or not ts:
            raise ValueError(f"{name}: one pressure and nonempty T required.")
        pressure = _number(ps[0], f"{name} pressure")
        values = data.get("values")
        if (pressure <= 0 or not isinstance(values, list) or len(values) != 1 or
            not isinstance(values[0], list) or len(values[0]) != len(ts) or
            any(not isinstance(row, list) or len(row) != 1 for row in values[0])):
            raise ValueError(f"{name}: positive P and values shape (1,nT,1) required.")
        for i, (t, value) in enumerate(zip(ts, values[0])):
            t = _number(t, f"{name} temperature")
            if t < 0:
                raise ValueError(f"{name}: negative temperatures refused.")
            observations.append({
                "source": name, "row_index": i, "reference": data["reference"],
                "comparison": mapping["id"], "output": data["output"],
                "temperature": t, "pressure": pressure,
                "observed": _number(value[0], f"{name} observation"),
            })
        entry.update(status="mapped", comparison=mapping["id"], point_count=len(ts))
        inventory.append(entry)
    return {"configuration": config, "target": target.to_dict(),
            "scope_phases": sorted(scope), "affected_phases": sorted(affected),
            "consumers": deepcopy(consumers), "inventory": inventory,
            "observations": observations, "source_snapshots": snapshots}


def _endmember_values(dbf, endpoint, requests):
    """Evaluate explicit endmember points in the supplied full phase definition."""
    import numpy as np
    from pycalphad import Model, calculate

    target = EndmemberTarget(**endpoint["target"])
    phase = dbf.phases.get(target.phase)
    if phase is None:
        return {}, "not_checked_missing_phase"
    if (tuple(phase.sublattices) != tuple(endpoint["site_ratios"]) or
        len(phase.constituents) != len(target.constituent_array) or any(
            row[0] not in {s.name for s in allowed}
            for row, allowed in zip(target.constituent_array, phase.constituents)
        )):
        return {}, "not_checked_incompatible_endmember"
    if any(k in phase.model_hints for k in ("ordered_phase", "disordered_phase")):
        return {}, "not_checked_ordering_coupling"
    model = Model(dbf, endpoint["components"], target.phase)
    if any(name not in dbf.refstates or "mass" not in dbf.refstates[name]
           for name in model.nonvacant_elements):
        return {}, "not_checked_missing_reference_metadata"
    selected = {i: row[0] for i, row in enumerate(target.constituent_array)}
    active = {(y.sublattice_index, y.species.name) for y in model.site_fractions}
    if any((i, name) not in active for i, name in selected.items()):
        return {}, "not_checked_inactive_endmember"
    points = np.array([[float(y.species.name == selected[y.sublattice_index])
                        for y in model.site_fractions]])
    values = {}
    for output, pressure in sorted({(o, p) for o, p, t in requests}):
        temperatures = sorted(t for o, p, t in requests
                              if o == output and p == pressure)
        result = calculate(
            dbf, endpoint["components"], target.phase, T=temperatures, P=pressure,
            N=1, output="heat_capacity" if output == "CPM" else output,
            model=model, points=points,
        )
        for t in temperatures:
            value = float(result["heat_capacity" if output == "CPM" else output]
                          .sel(T=t).squeeze())
            values[output, pressure, t] = value if math.isfinite(value) else None
    return values, "evaluated" if all(v is not None for v in values.values()) else (
        "not_checked_nonfinite_prediction"
    )


def _difference(left, right):
    if left is None or right is None:
        return None
    difference = left - right
    return difference if math.isfinite(difference) else None


def evaluate_endmember_review_context(
    before, proposed, *, data: dict, grid: list[float], pressure: float,
) -> dict:
    """Compare supplied databases; do not change a coefficient or fit any data."""
    if (not isinstance(grid, list) or not grid or any(
        type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in grid
    ) or type(pressure) not in (int, float) or not math.isfinite(pressure)
        or pressure <= 0):
        raise ValueError("Context requires an explicit finite positive grid/pressure.")
    config = data["configuration"]
    endpoints = config.get("endmembers", {})
    mappings = {c["id"]: c for c in config.get("comparisons", [])}
    needed = {term["endmember"] for row in data["observations"]
              for term in mappings[row["comparison"]]["terms"]}
    needed |= {name for name, endpoint in endpoints.items()
               if endpoint["target"]["phase"] in data["scope_phases"]}
    requests = {name: {(o, pressure, t) for o in PROPERTIES for t in sorted(set(grid))}
                for name in needed}
    for row in data["observations"]:
        if row["temperature"] <= 0:
            continue
        comparison = mappings[row["comparison"]]
        for term in comparison["terms"]:
            requests[term["endmember"]].add((
                comparison["property"], row["pressure"],
                term.get("temperature", row["temperature"]),
            ))
    values, statuses = {}, {}
    for label, dbf in (("before", before), ("after", proposed)):
        for name in sorted(needed):
            try:
                values[label, name], statuses[label, name] = _endmember_values(
                    dbf, endpoints[name], requests[name],
                )
            except NotImplementedError:
                values[label, name] = {}
                statuses[label, name] = "not_checked_unsupported_model"
    rows = deepcopy(data["observations"])
    for row in rows:
        comparison = mappings[row["comparison"]]
        for label in ("before", "after"):
            row[f"predicted_{label}"] = None
            row[f"status_{label}"] = "not_checked_nonpositive_temperature"
            if row["temperature"] <= 0:
                continue
            total, status = 0.0, "evaluated"
            for term in comparison["terms"]:
                name = term["endmember"]
                key = (comparison["property"], row["pressure"],
                       term.get("temperature", row["temperature"]))
                value = values[label, name].get(key)
                if value is None:
                    status = statuses[label, name]
                    if status == "evaluated":
                        status = "not_checked_nonfinite_prediction"
                    break
                total += term["coefficient"] * value
            if status == "evaluated" and not math.isfinite(total):
                status = "not_checked_nonfinite_combination"
            row[f"status_{label}"] = status
            if status == "evaluated":
                row[f"predicted_{label}"] = total
        for label in ("before", "after"):
            predicted = row[f"predicted_{label}"]
            row[f"residual_{label}"] = _difference(predicted, row["observed"])
        row["change"] = _difference(row["predicted_after"], row["predicted_before"])
    summaries = []
    for source in sorted({r["source"] for r in rows}):
        selected = [r for r in rows if r["source"] == source]
        summary = {"source": source, "comparison": selected[0]["comparison"],
                   "output": selected[0]["output"], "point_count": len(selected)}
        for label in ("before", "after"):
            errors = [r[f"residual_{label}"] for r in selected
                      if r[f"residual_{label}"] is not None]
            scale = max(map(abs, errors), default=0)
            if scale:
                mean_square = sum((e/scale)**2 for e in errors) / len(errors)
                rmse = scale * math.sqrt(mean_square)
            else:
                rmse = 0.0 if errors else None
            summary[label] = {"evaluated_count": len(errors),
                              "rmse": rmse}
        summaries.append(summary)
    effects = []
    for name in sorted(needed):
        endpoint = endpoints[name]
        effect_rows = []
        for output in PROPERTIES:
            for t in sorted(set(grid)):
                a, b = (values[label, name].get((output, pressure, t))
                        for label in ("before", "after"))
                effect_rows.append({"output": output, "temperature": t,
                                    "before": a, "after": b,
                                    "change": _difference(b, a)})
        roles = []
        if endpoint["target"] == data["target"]:
            roles.append("selected_endmember")
        if endpoint["target"]["phase"] in data["affected_phases"]:
            roles.append("shared_consumer_phase")
        if any(term["endmember"] == name for row in rows
               for term in mappings[row["comparison"]]["terms"]):
            roles.append("experimental_comparison_endpoint")
        effects.append({"id": name, **deepcopy(endpoint),
                        "rows": effect_rows, "roles": roles,
                        "before_status": statuses["before", name],
                        "after_status": statuses["after", name]})
    coverage = []
    for consumer in data["consumers"]:
        consumer_target = {"phase": consumer["phase"],
                           "constituent_array": consumer["constituent_array"]}
        matches = [effect for effect in effects if effect["target"] == consumer_target]
        complete = any(all(r["before"] is not None and r["after"] is not None
                           for r in effect["rows"]) for effect in matches)
        status = "sampled_endpoint_only" if complete else (
            "not_checked_unavailable_endpoint" if matches else
            "not_checked_missing_endmember_mapping"
        )
        coverage.append({**consumer, "mapped_endmembers": [e["id"] for e in matches],
                         "thermodynamic_status": status})
    result = {"schema_version": "1.0", "assessment_status": "unapproved",
              "scope_phases": data["scope_phases"],
              "configuration": config, "inventory": deepcopy(data["inventory"]),
              "observations": rows, "by_source": summaries,
              "endmember_effects": effects,
              "consumer_coverage": coverage,
              "unmapped_phases": sorted(set(data["scope_phases"]) - {
                  endpoint["target"]["phase"] for endpoint in endpoints.values()
              }),
              "limitations": [
                  "Descriptive before/after review, not fitting or acceptance.",
                  "Signs/references/bases are declared, not independently verified.",
                  "Missing mappings, formation conventions, and T=0 stay not_checked.",
                  "Endpoint sampling is not validation of alloy interactions.",
              ]}
    active = [r for r in result["inventory"] if r.get("in_context")
              and r["status"] != "disabled"]
    incomplete = (result["unmapped_phases"] or
                  any(r["status"] != "mapped" for r in active) or
                  any(r["change"] is None for r in rows) or
                  any(e["before_status"] != "evaluated" or
                      e["after_status"] != "evaluated" for e in effects) or
                  any(r["thermodynamic_status"] != "sampled_endpoint_only"
                      for r in coverage))
    result["coverage"] = {
        "status": "partial" if incomplete else (
            "sampled" if rows else "endpoints_only" if effects else "not_checked"
        ), "active_dataset_count": len(active),
        "mapped_dataset_count": sum(r["status"] == "mapped" for r in active),
        "unavailable_consumer_count": sum(
            r["thermodynamic_status"] != "sampled_endpoint_only" for r in coverage
        ),
    }
    json.dumps(result, allow_nan=False)
    return result
