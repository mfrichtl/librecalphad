"""Narrow unary observation reading and supplied-database evaluation.

Selection and physical reference declarations belong to the caller. No plugin
loading, fitting, registry changes, or implicit reference-state conversions.
"""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite numeric data.")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite numeric data.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite numeric data.")
    return result


def load_unary_thermochemical_data(
    directory: str | Path, *, phase: str, components: list[str],
    configuration: list[str], site_ratios: list[float],
    increment_reference_temperature: float,
) -> dict:
    """Read active exact-target CPM/GM/HM/SM/DH/DS unary JSON records.

    DH/DS are explicitly declared same-phase increments relative to the supplied
    temperature. Other labels, including interphase differences and formation
    properties, are inventoried as not selected, not silently interpreted.
    Numeric conversion only: no unit, molar-basis, or reference conversion.
    """
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("Thermochemical dataset root must be an existing directory.")
    tref = _number(increment_reference_temperature, "increment reference T")
    if tref <= 0:
        raise ValueError("Increment reference temperature must be positive.")
    observations, inventory = [], []
    for path in sorted(root.rglob("*.json")):
        raw = path.read_bytes()
        data = json.loads(raw)
        label = path.relative_to(root).as_posix()
        if not isinstance(data, dict):
            continue
        entry = {"source": label, "sha256": hashlib.sha256(raw).hexdigest(),
                 "output": data.get("output"), "phases": data.get("phases")}
        match = data.get("phases") == [phase] and data.get("components") == components
        if match and type(data.get("disabled", False)) is not bool:
            raise ValueError(f"{label}: disabled must be boolean.")
        if data.get("disabled", False):
            entry["status"] = "disabled"
        elif not match:
            entry["status"] = "outside_target"
        elif data.get("output") not in ("CPM", "GM", "HM", "SM", "DH", "DS"):
            entry["status"] = "unsupported_output"
        else:
            solver = data.get("solver", {})
            if not isinstance(solver, dict):
                raise ValueError(f"{label}: manual solver object required.")
            ratios = solver.get("sublattice_site_ratios")
            if not isinstance(ratios, list):
                raise ValueError(f"{label}: site ratios must be a list.")
            ratios = [_number(value, f"{label} site ratio") for value in ratios]
            if (solver.get("mode") != "manual" or
                solver.get("sublattice_configurations") != [configuration] or
                ratios != site_ratios):
                raise ValueError(
                    f"{label}: expected the declared unary configuration/basis."
                )
            reference = data.get("reference")
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"{label}: reference required.")
            conditions = data.get("conditions", {})
            if not isinstance(conditions, dict):
                raise ValueError(f"{label}: conditions object required.")
            ts, ps = conditions.get("T"), conditions.get("P")
            ts = ts if isinstance(ts, list) else [ts]
            ps = ps if isinstance(ps, list) else [ps]
            if len(ps) != 1 or not ts:
                raise ValueError(f"{label}: one pressure and nonempty T required.")
            pressure = _number(ps[0], f"{label} P")
            if pressure <= 0:
                raise ValueError(f"{label}: pressure must be positive.")
            values = data.get("values")
            if (not isinstance(values, list) or len(values) != 1 or
                not isinstance(values[0], list) or len(values[0]) != len(ts) or
                any(not isinstance(row, list) or len(row) != 1 for row in values[0])):
                raise ValueError(f"{label}: expected shape (1, number of T, 1).")
            for t, value in zip(ts, values[0]):
                t = _number(t, f"{label} T")
                if t < 0:
                    raise ValueError(f"{label}: negative T is unsupported.")
                observations.append({
                    "source": label, "reference": reference, "temperature": t,
                    "pressure": pressure, "output": data["output"],
                    "observed": _number(value[0], f"{label} observation"),
                    "reference_temperature": tref if data["output"] in ("DH", "DS")
                    else None,
                })
            entry["status"] = "selected"
            entry["point_count"] = len(ts)
        inventory.append(entry)
    if not observations:
        raise ValueError("No active supported unary thermochemical observations found.")
    return {"observations": observations, "inventory": inventory}


def evaluate_unary_rows(dbf, rows: list[dict], *, phase: str,
                        components: list[str]) -> list[dict]:
    """Evaluate an explicitly unary phase; preserve unavailable T=0 rows.

    Values use pycalphad's per-mole-of-atoms basis without conversion. The caller
    must establish its compatibility with the experimental measurement basis.
    """
    import numpy as np
    from pycalphad import calculate

    phase_obj = dbf.phases[phase]
    if any(len(row) != 1 for row in phase_obj.constituents):
        raise ValueError("Trial evaluation currently requires a strictly unary phase.")
    result = deepcopy(rows)
    requests = {}
    for row in rows:
        if row["temperature"] <= 0:
            continue
        output = {"CPM": "heat_capacity", "DH": "HM", "DS": "SM"}.get(
            row["output"], row["output"]
        )
        key = (output, row["pressure"])
        requests.setdefault(key, set()).add(row["temperature"])
        if row["output"] in ("DH", "DS"):
            requests[key].add(row["reference_temperature"])
    cache = {}
    for (output, pressure), temperatures in requests.items():
        temperatures = sorted(temperatures)
        calculated = calculate(
            dbf, components, phase, T=temperatures, P=pressure, N=1,
            output=output, points=np.ones((1, len(phase_obj.constituents))),
        )
        for t in temperatures:
            cache[output, pressure, t] = float(calculated[output].sel(T=t).squeeze())
    for row in result:
        row["predicted"] = None
        row["evaluation_status"] = "not_checked_nonpositive_temperature"
        if row["temperature"] <= 0:
            continue
        output = {"CPM": "heat_capacity", "DH": "HM", "DS": "SM"}.get(
            row["output"], row["output"]
        )
        value = cache[output, row["pressure"], row["temperature"]]
        if row["output"] in ("DH", "DS"):
            value -= cache[output, row["pressure"], row["reference_temperature"]]
        if not math.isfinite(value):
            raise ValueError(
                "Nonfinite generated-database prediction; trial cannot calibrate."
            )
        row["predicted"] = value
        row["evaluation_status"] = "evaluated"
    return result
