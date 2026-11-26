"""Fit a diamond Cp candidate from caller-selected ESPEI-format JSON files."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


PHASE = "DIAMOND_A4"
PRESSURE = 101325
BASIS = "J/(mol C·K), per mole of carbon atoms; no unit or site-ratio conversion"


def _finite(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _validate_dataset(dataset, label):
    solver = dataset.get("solver")
    if (
        not isinstance(solver, dict)
        or solver.get("mode") != "manual"
        or solver.get("sublattice_configurations") != [["C"]]
        or solver.get("sublattice_site_ratios") != [1]
        or not _finite(solver["sublattice_site_ratios"][0])
    ):
        raise ValueError(f"{label}: expected one manual C endmember on one unit site.")
    conditions = dataset.get("conditions")
    if not isinstance(conditions, dict):
        raise ValueError(f"{label}: expected explicit T and P conditions.")
    pressure = conditions.get("P")
    if pressure != PRESSURE and pressure != [PRESSURE]:
        raise ValueError(f"{label}: expected one pressure of {PRESSURE} Pa.")
    temperatures = conditions.get("T")
    if (
        not isinstance(temperatures, list) or not temperatures
        or any(not _finite(t) or t <= 0 for t in temperatures)
    ):
        raise ValueError(f"{label}: expected a nonempty list of positive finite temperatures.")
    values = dataset.get("values")
    if (
        not isinstance(values, list) or len(values) != 1
        or not isinstance(values[0], list) or len(values[0]) != len(temperatures)
        or any(not isinstance(row, list) or len(row) != 1
               or not _finite(row[0]) or row[0] <= 0 for row in values[0])
    ):
        raise ValueError(f"{label}: expected positive finite CPM values of shape (1, len(T), 1).")
    reference = dataset.get("reference")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"{label}: expected a nonempty reference.")


def _load_diamond_datasets(directory):
    datasets, sources = [], []
    for path in sorted(directory.rglob("*.json")):
        if not path.is_file():
            continue
        label = path.relative_to(directory).as_posix()
        raw = path.read_bytes()
        try:
            dataset = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Invalid dataset JSON: {label}") from exc
        if not isinstance(dataset, dict) or (
            dataset.get("components"), dataset.get("phases"), dataset.get("output")
        ) != (["C"], [PHASE], "CPM"):
            continue
        if type(dataset.get("disabled", False)) is not bool:
            raise ValueError(f"{label}: disabled must be a boolean.")
        if dataset.get("disabled", False):
            continue
        _validate_dataset(dataset, label)
        datasets.append(dataset)
        sources.append({"dataset": label, "sha256": sha256(raw).hexdigest()})
    if not datasets:
        raise ValueError(f"No active {PHASE} CPM data found.")
    return datasets, sources


def _recipe(model):
    if model == "debye":
        return {"debye": {"theta": [2100., [500., 4000.], "fit"]}}, {"debye": {"theta": 2000.}}
    if model != "acoustic-einstein":
        raise ValueError(f"Unknown diamond Cp model: {model}")
    x = "(T/1000)"
    acoustic = f"({x}**2/({x}**2+a**2))**(3/2)"

    def einstein(theta):
        y = f"({theta}/{x})"
        return f"{y}**2*exp(-{y})/(1-exp(-{y}))**2"

    optical = f"v*{einstein('b')} + (1-v)*{einstein('c')}"
    correction = f"k*{x}**4/(1+{x}**3)"
    # a, b, and c are temperatures divided by 1000 K. Separate the two
    # Einstein temperature bounds to prevent equivalent swapped mode labels.
    symbolic = {
        "expression": f"24.943416*(w*{acoustic} + (1-w)*({optical}) + {correction})",
        "a": [.3, [.02, 3.], "fit"],
        "b": [.8, [.05, 1.], "fit"],
        "c": [1.8, [1., 6.], "fit"],
        "w": [.24, [0., 1.], "fit"],
        "v": [.3, [0., 1.], "fit"],
        "k": [.05, [0., 1.], "fit"],
    }
    return {"symbolic": symbolic}, {
        "symbolic": {name: symbolic[name][0] for name in ("a", "b", "c", "w", "v", "k")}
    }


def run_diamond_candidate_fit(datasets_directory: Path, output_directory: Path, *, model: str):
    """Fit and save an unapproved Cp candidate; do not export or update any inputs."""
    from libreCalphad.fitting import fit_heat_capacity_candidate, save_candidate

    if not datasets_directory.is_dir():
        raise ValueError("Datasets must be an existing directory.")
    if output_directory.exists() or output_directory.is_symlink():
        raise FileExistsError("The candidate output directory must be new.")
    if not output_directory.parent.is_dir():
        raise ValueError("The output parent directory must exist.")
    datasets, sources = _load_diamond_datasets(datasets_directory)
    models, scales = _recipe(model)
    candidate = fit_heat_capacity_candidate(
        datasets, models, normalization_basis=BASIS, optimizer_backend="least-squares",
        parameter_scales=scales,
        provenance={
            "driver": {"name": Path(__file__).name, "sha256": sha256(Path(__file__).read_bytes()).hexdigest()},
            "recipe": model,
            "target": {"phase": PHASE, "configuration": ["C"], "site_ratios": [1]},
            "sources": sources,
            "pressure_Pa": PRESSURE,
            "pressure_handling": "Nominal assessment pressure only; no pressure term or conversion.",
            "data_handling": "All selected rows as supplied, including overlap. No synthetic targets.",
        },
    )
    save_candidate(candidate, output_directory, temperature_breaks=(100., 300.))
    return candidate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("debye", "acoustic-einstein"), required=True)
    args = parser.parse_args(argv)
    try:
        candidate = run_diamond_candidate_fit(args.datasets, args.output_dir, model=args.model)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(f"{PHASE} {args.model}: {candidate.outcome}; objective={candidate.objective_value:g}")
    print(f"Unapproved Cp-only candidate: {args.output_dir / 'report.html'}")
    return 0 if candidate.outcome == "converged" else 1


if __name__ == "__main__":
    raise SystemExit(main())
