"""Audit explicitly selected FE export inputs without changing the assessment."""

import argparse
from pathlib import Path

from libreCalphad.databases.endmember_audit_runner import run_endmember_audit_files


def _models(entry):
    from libreCalphad.models.energy import create_espei_custom_refstate_stable
    return create_espei_custom_refstate_stable(entry)


def _alias_0_10000(entry):
    import symengine as se
    temperature = se.Symbol("T")
    return se.Piecewise(
        (se.Symbol(entry), se.And(temperature > 0, temperature < 10000.0)),
        (0, True),
    )


def _trusted_sympy(text):
    import sympy as sp
    return sp.sympify(text)


def _validate_fe(config):
    for target in config["targets"]:
        labels = [row[0] for row in target["constituent_array"]]
        if target["phase"] not in ("BCC_A2", "FCC_A1", "LIQUID", "GAS"):
            raise ValueError(
                "The FE driver supports explicit BCC_A2/FCC_A1/LIQUID/GAS targets."
            )
        if "FE" not in labels or set(labels) - {"FE", "VA"}:
            raise ValueError(
                "The FE driver requires FE endmembers with optional VA labels."
            )


def audit_fe_export(config_path, output_dir, *, runtime_tables=None):
    """Write a read-only FE report using explicit paths and supplied loaded tables.

    Runtime labels are defined in the plan. This function does not import the
    reference-state plugin or ESPEI; pass their already-loaded tables explicitly.
    The trusted_sympy parser is opt-in and must not receive untrusted expressions.
    """
    return run_endmember_audit_files(
        config_path, output_dir, runtime_tables=runtime_tables,
        builders={"LCRefState.models": _models,
                  "LCRefState.alias_0_10000": _alias_0_10000},
        parsers={"trusted_sympy": _trusted_sympy}, validate_config=_validate_fe,
        driver_name="FE.audit_export",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New report directory, separate from assessment inputs")
    args = parser.parse_args(argv)
    try:
        report = audit_fe_export(args.config, args.output_dir)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    summary = report["summary"]
    print(f"{summary['status']}: {summary['checks_planned']} declared checks; "
          f"complete={summary['complete']}. Report: audit.json")
    print("CLI runtime tables are unavailable; use audit_fe_export to supply them.")
    print("Declared transfer checks only; no thermodynamic validation or approval.")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
