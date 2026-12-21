"""Joint affine Gibbs corrections from explicitly aligned observation rows."""

import math


OUTPUTS = ("GM", "HM", "SM", "DH", "DS")


def _finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _volume_terms(molar_volume):
    from pycalphad import variables as v

    from libreCalphad.models.energy import volume_gibbs

    gibbs = volume_gibbs(molar_volume)
    volume = gibbs.diff(v.P)
    entropy = -gibbs.diff(v.T)
    contributions = {
        "GM": gibbs, "HM": gibbs + v.T*entropy, "SM": entropy,
    }

    def evaluate(output, temperature, pressure):
        state = {v.T: temperature, v.P: pressure}
        try:
            molar_value = float(volume.subs(state))
            value = float(contributions[output].subs(state))
        except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Undefined molar volume or {output} pressure contribution at "
                f"T={temperature:g} K, P={pressure:g} Pa."
            ) from exc
        if not math.isfinite(molar_value) or molar_value <= 0:
            raise ValueError(f"Molar volume must be positive and finite at T={temperature:g} K.")
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {output} pressure contribution.")
        return value

    return gibbs, evaluate


def fit_thermochemical_offsets(
    rows: list[dict], *, scales: dict[str, float], reference_convention: str,
    normalization_basis: str, molar_volume=None,
) -> dict:
    """Fit delta_G = delta_H - T*delta_S without changing Cp.

    Rows supply output, temperature, observed, predicted, and optional weight
    (default 1). DH/DS mean same-phase temperature increments, NEVER interphase
    differences. Their sensitivity is exactly zero. GM/HM/SM must already use a
    common fixed reference convention and normalization; neither is inferred.

    With ``molar_volume``, predictions must exclude volume work. The fixed volume
    in m³/mol is a scalar or trusted T expression on the same molar basis.
    Each row then requires pressure in Pa. DH/DS use the row pressure at both
    temperatures. The volume term is part of the baseline, not a fitted offset.

    Minimize sum(weight*((prediction+correction-observed)/scale)**2). Scales have
    the units of their property, and are not uncertainties unless established by
    the caller. Rank-deficient problems return no applicable correction; a
    minimum-norm vector is not a uniquely determined physical offset.
    """
    import numpy as np

    for name, text in (("reference_convention", reference_convention),
                       ("normalization_basis", normalization_basis)):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{name} must be explicitly declared.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Nonempty aligned observation rows required.")
    if not isinstance(scales, dict):
        raise ValueError("scales must map each supplied output to a positive scale.")
    scales = {key: _finite(value, f"scales.{key}") for key, value in scales.items()}
    if any(key not in OUTPUTS or value <= 0 for key, value in scales.items()):
        raise ValueError("Only GM/HM/SM/DH/DS positive scales are supported.")
    if molar_volume is not None:
        from libreCalphad.models.energy import VOLUME_REFERENCE_PRESSURE

        volume_gibbs, evaluate_volume = _volume_terms(molar_volume)
    design, target, factors, prepared = [], [], [], []
    for i, source in enumerate(rows):
        if not isinstance(source, dict):
            raise ValueError(f"rows[{i}] must be an observation object.")
        output = source.get("output")
        if output not in OUTPUTS or output not in scales:
            raise ValueError(f"rows[{i}]: unsupported output or missing scale.")
        t = _finite(source.get("temperature"), f"rows[{i}].temperature")
        if t <= 0:
            raise ValueError("Offset rows require strictly positive temperatures.")
        observed = _finite(source.get("observed"), f"rows[{i}].observed")
        predicted = _finite(source.get("predicted"), f"rows[{i}].predicted")
        weight = _finite(source.get("weight", 1.0), f"rows[{i}].weight")
        if weight <= 0:
            raise ValueError("Every included observation must have positive weight.")
        if output in ("DH", "DS"):
            tref = _finite(source.get("reference_temperature"),
                           f"rows[{i}].reference_temperature")
            if tref <= 0:
                raise ValueError("Increment reference temperatures must be positive.")
        volume_evidence = {}
        if molar_volume is not None:
            pressure = _finite(source.get("pressure"), f"rows[{i}].pressure")
            if pressure < 0:
                raise ValueError(f"rows[{i}].pressure must be nonnegative (absolute Pa).")
            volume_output = {"DH": "HM", "DS": "SM"}.get(output, output)
            contribution = evaluate_volume(volume_output, t, pressure)
            if output in ("DH", "DS"):
                contribution -= evaluate_volume(volume_output, tref, pressure)
            volume_evidence = {
                "pressure": pressure, "predicted_without_volume": predicted,
                "volume_contribution": contribution,
            }
            predicted += contribution
        sensitivity = {"GM": [1.0, -t], "HM": [1.0, 0.0],
                       "SM": [0.0, 1.0], "DH": [0.0, 0.0],
                       "DS": [0.0, 0.0]}[output]
        factor = math.sqrt(weight) / scales[output]
        design.append(sensitivity)
        target.append(observed - predicted)
        factors.append(factor)
        prepared.append({
            "output": output, "temperature": t, "observed": observed,
            "predicted_before": predicted, "weight": weight,
            "scale": scales[output], "sensitivity": sensitivity,
            "source": source.get("source"), "reference": source.get("reference"),
            "reference_temperature": source.get("reference_temperature"),
            **volume_evidence,
        })
    matrix = np.array(design) * np.array(factors)[:, None]
    rhs = np.array(target) * np.array(factors)
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise ValueError("Scaled offset problem is nonfinite; review units/scales.")
    # Equilibrate columns so entropy units and temperature do not arbitrarily
    # determine the numerical rank threshold. Do not include insensitive rows.
    norms = np.linalg.norm(matrix, axis=0)
    norms[norms == 0] = 1.0
    if not np.all(np.isfinite(norms)):
        raise ValueError("Offset design column norms overflowed.")
    sensitive = np.any(np.array(design) != 0, axis=1)
    solution, _, rank, singular = np.linalg.lstsq(
        matrix[sensitive] / norms, rhs[sensitive], rcond=None,
    )
    solution = solution / norms
    if not np.all(np.isfinite(solution)):
        raise ValueError("Offset solution is nonfinite.")
    applicable = int(rank) == 2
    for row in prepared:
        residual = row["predicted_before"] - row["observed"]
        row["residual_before"] = residual
        correction = float(np.dot(row["sensitivity"], solution)) if applicable else None
        row["predicted_after"] = (
            row["predicted_before"] + correction if applicable else None
        )
        row["residual_after"] = residual + correction if applicable else None
        row["constrains_offsets"] = any(row["sensitivity"])

    def summary(selected):
        same_output = len({row["output"] for row in selected}) == 1
        result = {"point_count": len(selected), "sensitive_point_count": sum(
            row["constrains_offsets"] for row in selected
        ), "absolute_metrics_scope": "single_output" if same_output else
        "not_pooled_across_outputs"}
        for suffix in ("before", "after"):
            values = [r[f"residual_{suffix}"] for r in selected]
            result[suffix] = None if not selected or any(
                value is None for value in values
            ) else {
                "bias": float(np.mean(values)) if same_output else None,
                "rmse": float(np.linalg.norm(values) / math.sqrt(len(values)))
                if same_output else None,
                "scaled_sum_squares": float(sum(
                    r["weight"] * (r[f"residual_{suffix}"] / r["scale"])**2
                    for r in selected
                )),
            }
        return result

    result = {
        "schema_version": "1.0", "status": "determined" if applicable else
        "underdetermined", "assessment_status": "unapproved",
        "correction_definition": "delta_G = delta_H - T*delta_S; delta_Cp = 0",
        "delta_H": float(solution[0]) if applicable else None,
        "delta_S": float(solution[1]) if applicable else None,
        "rank": int(rank), "parameter_count": 2,
        "equilibrated_singular_values": singular.tolist(),
        "scales": scales, "reference_convention": reference_convention,
        "normalization_basis": normalization_basis,
        "summary": summary(prepared),
        "by_output": {
            output: summary([r for r in prepared if r["output"] == output])
            for output in OUTPUTS
        },
        "by_source": [
            {"source": source, **summary([
                r for r in prepared if r["source"] == source
            ])}
            for source in sorted({r["source"] for r in prepared}, key=str)
        ],
        "rows": prepared,
        "limitations": [
            "In-sample calibration, not independent validation or acceptance.",
            "DH/DS increments have zero offset sensitivity and cannot anchor offsets.",
            "Source tables may be correlated; no independence or uncertainty inferred.",
            "Reference conventions and normalization are declared, not verified.",
        ],
    }
    if molar_volume is not None:
        result["volume_model"] = {
            "gibbs_expression": str(volume_gibbs),
            "reference_pressure": VOLUME_REFERENCE_PRESSURE,
            "pressure_units": "Pa", "molar_volume_units": "m^3/mol",
            "normalization_basis": normalization_basis,
        }
    # Refuse overflow in derived diagnostics instead of emitting invalid JSON.
    import json
    json.dumps(result, allow_nan=False)
    return result
