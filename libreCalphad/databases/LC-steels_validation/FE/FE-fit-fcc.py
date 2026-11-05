"""Fit an unapproved FCC Fe Cp candidate and save a separate review bundle.

No registry, SER metadata, database, shared fit artifact, or input configuration
is updated. All paths are explicit and relative paths use the working directory.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from libreCalphad.fitting import CandidateFit


NORMALIZATION_BASIS = (
    "Cp on the supplied FE-VA experimental measurement basis; "
    "no unit or site-ratio conversion applied; normalization not independently verified"
)


def _number(value, name, *, finite=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} must be numeric.")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if finite and not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _prepare_dataset(dataset, label):
    """Validate/convert only the supported one-pressure, one-endmember CPM shape."""
    result = deepcopy(dataset)
    conditions = result.get("conditions")
    solver = result.get("solver")
    if not isinstance(conditions, dict) or not isinstance(solver, dict):
        raise ValueError(f"{label}: conditions and a manual endmember solver required.")
    if solver.get("mode") != "manual" or solver.get("sublattice_configurations") != (
        [["FE", "VA"]]
    ):
        raise ValueError(f"{label}: expected one manual FE:VA endmember configuration.")
    ratios = solver.get("sublattice_site_ratios")
    if not isinstance(ratios, list) or len(ratios) != 2:
        raise ValueError(f"{label}: two positive sublattice site ratios required.")
    solver["sublattice_site_ratios"] = [
        _number(value, f"{label} site ratio", finite=True) for value in ratios
    ]
    if any(value <= 0 for value in solver["sublattice_site_ratios"]):
        raise ValueError(f"{label}: site ratios must be positive.")
    temperatures = conditions.get("T")
    if not isinstance(temperatures, list):
        temperatures = [temperatures]
    if not temperatures:
        raise ValueError(f"{label}: at least one temperature required.")
    temperatures = [_number(t, f"{label} T", finite=True) for t in temperatures]
    if any(t < 0 for t in temperatures):
        raise ValueError(f"{label}: temperatures must be nonnegative.")
    pressure = conditions.get("P")
    pressures = pressure if isinstance(pressure, list) else [pressure]
    if len(pressures) != 1:
        raise ValueError(f"{label}: exactly one positive pressure required.")
    pressure_value = _number(pressures[0], f"{label} P", finite=True)
    if pressure_value <= 0:
        raise ValueError(f"{label}: exactly one positive pressure required.")
    conditions["P"] = [pressure_value] if isinstance(pressure, list) else pressure_value
    conditions["T"] = temperatures
    values = result.get("values")
    if (
        not isinstance(values, list) or len(values) != 1
        or not isinstance(values[0], list) or len(values[0]) != len(temperatures)
        or any(not isinstance(row, list) or len(row) != 1 for row in values[0])
    ):
        raise ValueError(f"{label}: CPM values must have shape (1, number of T, 1).")
    # As in ESPEI's numeric cleaning, retain nonfinite observations for the fitter
    # to classify as an invalid result; never drop them or change their weight.
    result["values"] = [[[_number(row[0], f"{label} CPM")] for row in values[0]]]
    if not isinstance(result.get("reference"), str) or not result["reference"].strip():
        raise ValueError(f"{label}: a nonempty reference string required.")
    return result


def _load_fcc_datasets(directory):
    selected, sources = [], []
    for path in sorted(directory.rglob("*.json")):
        if not path.is_file():
            continue
        label = path.relative_to(directory).as_posix()
        raw = path.read_bytes()
        try:
            dataset = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Invalid dataset JSON: {label}") from exc
        if not isinstance(dataset, dict) or not (
            dataset.get("phases") == ["FCC_A1"]
            and dataset.get("components") == ["FE", "VA"]
            and dataset.get("output") == "CPM"
        ):
            continue
        if type(dataset.get("disabled", False)) is not bool:
            raise ValueError(f"{label}: disabled must be a boolean.")
        if dataset.get("disabled", False):
            continue
        selected.append(_prepare_dataset(dataset, label))
        sources.append({"dataset": label, "sha256": hashlib.sha256(raw).hexdigest()})
    if not selected:
        raise ValueError("No active CPM datasets found for FCC_A1 ['FE', 'VA'].")
    return selected, sources


def run_fcc_candidate_fit(
    datasets_directory: str | Path,
    models_file: str | Path,
    output_directory: str | Path,
    *,
    normalization_basis: str = NORMALIZATION_BASIS,
) -> CandidateFit:
    """Select FCC Fe data, fit, save, and return the unapproved candidate."""
    from libreCalphad.fitting import fit_heat_capacity_candidate, save_candidate

    datasets_directory, models_file = Path(datasets_directory), Path(models_file)
    output_directory = Path(output_directory)
    if not datasets_directory.is_dir():
        raise ValueError("Dataset directory does not exist or is not a directory.")
    if not models_file.is_file():
        raise ValueError("Models input does not exist or is not a file.")
    if output_directory.exists() or output_directory.is_symlink():
        raise FileExistsError(
            "Output directory must be new; existing paths are refused."
        )
    if not output_directory.parent.is_dir():
        raise ValueError("Output parent directory must already exist.")
    if not isinstance(normalization_basis, str) or not normalization_basis.strip():
        raise ValueError("normalization_basis must be a nonempty declaration.")
    raw_models = models_file.read_bytes()
    configuration = json.loads(raw_models)
    models = configuration.get("FCC_A1") if isinstance(configuration, dict) else None
    if not isinstance(models, dict) or not models:
        raise ValueError("Models input must contain a nonempty FCC_A1 configuration.")
    if "xiong" in models:
        magnetic = models["xiong"]
        p = magnetic.get("p") if isinstance(magnetic, dict) else None
        if not isinstance(p, list) or not p or not (
            p[0] == 0.25 and "fix" in p and "fit" not in p
        ):
            raise ValueError(
                "FCC Xiong p must be fixed at 0.25; input was not changed."
            )
    datasets, sources = _load_fcc_datasets(datasets_directory)
    candidate = fit_heat_capacity_candidate(
        datasets, models, normalization_basis=normalization_basis,
        provenance={
            "driver": "FE-fit-fcc.py",
            "target": {"phase": "FCC_A1", "constituent_array": [["FE"], ["VA"]]},
            "selection": {"phases": ["FCC_A1"], "components": ["FE", "VA"],
                          "output": "CPM", "include_disabled": False},
            "dataset_count": len(datasets), "sources": sources,
            "models_source": {"name": models_file.name,
                              "sha256": hashlib.sha256(raw_models).hexdigest()},
            "input_conversion": "T, P, site ratios, and CPM converted to floats only.",
            "pressure_handling": (
                "P retained as provenance; Cp models depend on T only."
            ),
        },
    )
    save_candidate(candidate, output_directory)
    return candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=True,
                        help="Root of the ESPEI-format dataset JSON tree")
    parser.add_argument("--models", type=Path, required=True,
                        help="Settings JSON containing FCC_A1, e.g. FE-params.json")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New candidate directory; its parent must exist")
    parser.add_argument("--normalization-basis", default=NORMALIZATION_BASIS,
                        help="Measurement-basis declaration, not a unit conversion")
    args = parser.parse_args(argv)
    try:
        candidate = run_fcc_candidate_fit(
            args.datasets, args.models, args.output_dir,
            normalization_basis=args.normalization_basis,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ArithmeticError,
            AssertionError) as exc:
        parser.error(str(exc))
    print(f"FE FCC_A1 candidate: {candidate.outcome}; "
          f"objective={candidate.objective_value:g}")
    print(f"Reports: {args.output_dir / 'report.html'} and {args.output_dir / 'report.md'}")
    print("Unapproved candidate; no assessment inputs, databases, "
          "or registries updated.")
    return 0 if candidate.outcome in ("converged", "not_optimized") else 1


if __name__ == "__main__":
    raise SystemExit(main())
