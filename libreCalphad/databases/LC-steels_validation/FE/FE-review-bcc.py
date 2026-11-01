"""Generate disposable BCC FE trial databases and jointly calibrate H/S offsets.

Trusted local inputs only. Never updates the live assessment or promotes results.
"""

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("candidate-directory", "models-file", "datasets-directory",
                 "registry-file", "ser-file", "seed-database", "plugin-source",
                 "output-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--energy-scale", type=float, required=True,
                        help="Residual scale in J/mol; not an inferred uncertainty")
    parser.add_argument("--entropy-scale", type=float, required=True,
                        help="Residual scale in J/(mol K); also used for DS")
    for flag in ("review-reason", "reference-convention", "normalization-basis"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--increment-reference-temperature", type=float, default=298.15)
    parser.add_argument("--acknowledge-nonconverged", action="store_true")
    parser.add_argument("--trusted-inputs", action="store_true", required=True,
                        help="Acknowledge executing trusted plugin/symbolic inputs")
    args = parser.parse_args(argv)
    from libreCalphad.fitting.unary_trial import run_unary_thermochemical_trial

    try:
        report = run_unary_thermochemical_trial(_configuration(args), args.output_dir)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Unapproved BCC trial: offsets {report['offset_status']}")
    print(f"Report: {args.output_dir / 'report.html'}")
    print("No live registry, SER metadata, or databases updated.")
    return 0 if report["offset_status"] == "determined" else 1


def _configuration(args):
    # FE-specific target and branch probes belong here, not in reusable fitting.
    configuration = json.loads(args.models_file.read_bytes())["BCC_A2"]
    grid = [float(t) for t in range(1, 2302, 5)] + [298.15]
    for model, key in (("xiong", "Tc"), ("xiong", "Tn"), ("melt", "T_melt")):
        if key in configuration.get(model, {}):
            boundary = configuration[model][key][0]
            grid.extend([boundary - 0.001, boundary, boundary + 0.001])
    # Include RETURNED named branch temperatures, not just initial settings.
    candidate = json.loads((args.candidate_directory / "candidate.json").read_bytes())
    if "xiong" in configuration:
        p = configuration["xiong"].get("p", [])
        if (not p or p[0] != 0.37 or "fix" not in p or "fit" in p or
            candidate["coefficients"]["xiong"]["p"] != 0.37):
            raise ValueError("BCC Xiong p must remain fixed at 0.37.")
    for model, key in (("xiong", "Tc"), ("xiong", "Tn"), ("melt", "T_melt")):
        boundary = candidate.get("coefficients", {}).get(model, {}).get(key)
        if isinstance(boundary, (int, float)):
            grid.extend([boundary - 0.001, boundary, boundary + 0.001])
    for model, definition in configuration.items():
        if model.startswith("symbolic"):
            for boundary in definition.get("temp_bounds", []):
                if isinstance(boundary, (int, float)) and 0 < boundary < 10000:
                    grid.extend([boundary - 0.001, boundary, boundary + 0.001])
    config = {key: str(getattr(args, key)) for key in (
        "candidate_directory", "models_file", "datasets_directory", "registry_file",
        "ser_file", "seed_database", "plugin_source",
    )}
    config.update({key: getattr(args, key) for key in (
        "review_reason", "reference_convention", "normalization_basis",
        "increment_reference_temperature", "acknowledge_nonconverged", "trusted_inputs",
    )})
    config.update({
        "target": {"element": "FE", "phase": "BCC_A2", "components": ["FE", "VA"],
                   "configuration": ["FE", "VA"], "site_ratios": [1, 3],
                   "stable_symbol": "GHSERFE"},
        "scales": {"GM": args.energy_scale, "HM": args.energy_scale,
                   "DH": args.energy_scale, "SM": args.entropy_scale,
                   "DS": args.entropy_scale},
        "grid": sorted(set(grid)), "pressure": 101325.0,
    })
    return config


if __name__ == "__main__":
    raise SystemExit(main())
