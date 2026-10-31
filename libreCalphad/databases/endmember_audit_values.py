"""Model-input snapshots with explicit support for unbounded temperatures.

Source artifacts may use numeric infinities as endpoints of a two-item
temp_bounds sequence. Reports encode those endpoints, never emit nonstandard
JSON numbers, and never reinterpret strings or tagged report values as numbers.
"""

import json
import math

from libreCalphad.databases.endmember_audit import JSONValue, _json_snapshot


def _model_snapshot(
    value: JSONValue, name: str, *, for_report: bool = False
) -> JSONValue:
    """Detach model input, validating infinities only in temp_bounds endpoints.

    Builders receive numeric infinities; report snapshots encode them as
    {"kind": "nonfinite", "value": "Infinity"} (or "-Infinity"). NaN and
    nonfinite coefficients/metadata remain invalid. This does not validate the
    scientific ordering, units, or applicability of a supplied interval.
    """
    try:
        # Reject cycles and scientific objects before traversing the input.
        encoded = json.dumps(value, allow_nan=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must contain finite JSON-compatible model input, except "
            "numeric infinite temp_bounds endpoints."
        ) from exc

    def represent(item, location, *, bounds=False, endpoint=False):
        if isinstance(item, dict):
            return {
                key: represent(child, f"{location}.{key}", bounds=key == "temp_bounds")
                for key, child in item.items()
            }
        if isinstance(item, (list, tuple)):
            return [
                represent(child, f"{location}[{index}]",
                          endpoint=bounds and len(item) == 2)
                for index, child in enumerate(item)
            ]
        if isinstance(item, float) and not math.isfinite(item):
            if endpoint and math.isinf(item):
                return {"kind": "nonfinite",
                        "value": "Infinity" if item > 0 else "-Infinity"}
            raise ValueError(
                f"{location} must be a finite JSON-compatible value; "
                "numeric Infinity/-Infinity is allowed "
                "only at endpoints of a two-item temp_bounds sequence."
            )
        return item

    report = _json_snapshot(represent(value, name), name)
    return report if for_report else json.loads(encoded)
