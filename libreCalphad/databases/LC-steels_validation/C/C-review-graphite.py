"""Review a frozen five-mode graphite fit before selecting Gibbs calibration anchors."""

import argparse
from base64 import b64encode
from collections import defaultdict
import csv
from html import escape
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

import numpy as np

from libreCalphad.atomic_io import write_json_atomic, write_xml_atomic
from libreCalphad.fitting.unary_trial import (
    _candidate, _export_models, _hash, _read_json, _require_candidate_target, _stage,
)
from libreCalphad.models import energy


PHASE = "GRAPHITE_A9"
PRESSURE = 101325
T_REF = 298.15
WINDOW = [0., 10000.]
BASIS = "J/(mol C·K), per mole of carbon atoms; no unit or site-ratio conversion"
TARGET = {"phase": PHASE, "configuration": ["C"], "site_ratios": [1]}
PROPERTIES = {
    "CPM": ("Cp", "J/(mol C·K)"),
    "DH": ("H(T) − H(0 K)", "J/mol C"),
    "HM": ("H(T) − H(298.15 K)", "J/mol C"),
    "SM": ("Absolute S(T)", "J/(mol C·K)"),
    "GM": ("G(T) − H(298.15 K)", "J/mol C"),
}


def verify_bundle(directory):
    manifest = _read_json(directory / "manifest.json")
    if (directory / ".incomplete").exists() or manifest["completion_status"] != "complete":
        raise ValueError("Expected a complete bundle.")
    for name, entry in manifest["files"].items():
        path = directory / name
        if (path.is_symlink() or not path.resolve().is_relative_to(directory.resolve())
                or _hash(path) != entry["sha256"]):
            raise ValueError(f"Bundle hash/path verification failed: {name}")
    return manifest


def frozen_models(directory):
    manifest = verify_bundle(directory)
    if (manifest.get("role") != "fixed_weight_graphite_Cp_candidate"
            or not {"physical-parameters.json", "source-models.json", "inputs/C-002.txt",
                    "candidate/manifest.json"}.issubset(manifest["files"])):
        raise ValueError("Expected the fixed-weight graphite Cp evidence.")
    candidate = _candidate(directory / "candidate")
    _require_candidate_target(candidate, TARGET)
    if (candidate["outcome"] != "converged"
            or candidate["provenance"]["normalization_basis"] != BASIS):
        raise ValueError("Expected a converged graphite Cp fit on the carbon molar basis.")
    fixed = _export_models(candidate, _read_json(directory / "source-models.json")[PHASE],
                           default_symbolic_export_window=WINDOW)
    coeff = candidate["coefficients"]["symbolic"]
    expected_names = {"a", "b", *(f"ratio{i}" for i in range(1, 5)),
                      *(f"theta{i}" for i in range(1, 6))}
    if set(fixed) != {"symbolic"} or set(coeff) != expected_names:
        raise ValueError("Expected only the five named modes and the a*T+b*T**4 terms.")
    ratios = [coeff[f"ratio{i}"] for i in range(1, 5)] + [1.]
    theta = [coeff[f"theta{i}"] for i in range(1, 6)]
    weights = [ratio / sum(ratios) for ratio in ratios]
    physical = dict(theta_K=theta, weights=weights, linear_Cp=coeff["a"], quartic_Cp=coeff["b"])
    if physical != _read_json(directory / "physical-parameters.json"):
        raise ValueError("The saved physical summary differs from the named Cp coefficients.")
    models = {
        "weighted_einstein": {"theta": theta, "weights": weights},
        "symbolic": {"expression": "a*T+b*T**4", "a": [coeff["a"]], "b": [coeff["b"]],
                     "temp_bounds": WINDOW},
    }
    original = fixed["symbolic"]["expression"]
    expected_terms = []
    for i in range(1, 6):
        x = f"(theta{i}/T)"
        factor = f"ratio{i}*" if i < 5 else ""
        expected_terms.append(f"{factor}{x}**2*exp(-{x})/(1-exp(-{x}))**2")
    expected = f"{3*energy.R!r}*({' + '.join(expected_terms)})/(1+ratio1+ratio2+ratio3+ratio4)+a*T+b*T**4"
    if energy.sp.sympify(original) != energy.sp.sympify(expected):
        raise ValueError("The original Cp expression is not the declared five-mode formula.")
    return candidate, models


def analytic_properties(t, models):
    """Independent thermal formula; zero limits, no zero-point or affine energy."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(models["weighted_einstein"]["theta"]) / t[:, None]
    w = np.asarray(models["weighted_einstein"]["weights"])
    q = np.exp(-x)
    denominator = -np.expm1(-x)
    a, b = (models["symbolic"][key][0] for key in ("a", "b"))
    cp = 3 * energy.R * ((x*x*q / denominator**2) @ w) + a*t + b*t**4
    h = 3 * energy.R * ((np.asarray(models["weighted_einstein"]["theta"])*q
                         / denominator) @ w) + a*t**2/2 + b*t**5/5
    s = 3 * energy.R * ((x*q/denominator - np.log1p(-q)) @ w) + a*t + b*t**4/4
    return {"CPM": cp, "HM": h, "SM": s, "GM": h-t*s}


def table_rows(dataset_dir, janaf, frozen_cp):
    """Use explicit, source-specific comparisons rather than infer meaning from DH/HM labels."""
    jan = [line.split() for line in janaf.read_text().splitlines()[2:] if line.strip()]
    rows = []

    def append(source, prop, temperatures, values):
        for t, y in zip(temperatures, values, strict=True):
            scope = "extension above 3000 K" if t > 3000 else "through 3000 K"
            if source == "NBS Table 4":
                scope = "1–10 K" if t < 15 else "15–90 K" if t < 100 else "100–300 K"
            used = prop == "CPM" and t in frozen_cp[source]
            rows.append({"source": source, "property": prop, "T_K": t, "observed": y,
                         "scope": scope, "used_in_Cp_fit": used})

    tj = [float(row[0]) for row in jan]
    append("JANAF (Chase)", "GM", tj[1:], [-t*float(row[3]) for t, row in zip(tj[1:], jan[1:])])
    for source, ref, props in (
        ("JANAF (Chase)", "Chase1998", ("CPM", "HM", "SM")),
        ("NBS Table 4", "Corruccini1960", ("CPM", "DH")),
        ("Cox (CODATA)", "Cox1989", ("GM", "HM", "SM")),
    ):
        data = {}
        for prop in props:
            d = _read_json(dataset_dir / f"C-{prop}-{PHASE}-{ref}.json")
            if (d["phases"] != [PHASE] or d["components"] != ["C"] or d["output"] != prop
                    or d.get("disabled", False) or d["conditions"]["P"] != PRESSURE
                    or d["solver"] != {"mode": "manual", "sublattice_site_ratios": [1],
                                       "sublattice_configurations": [["C"]]}):
                raise ValueError(f"Unexpected graphite dataset mapping for {source}, {prop}.")
            t = d["conditions"]["T"]
            y = [row[0] for row in d["values"][0]]
            if source == "JANAF (Chase)":
                column, multiplier = {"CPM": (1, 1), "HM": (4, 1000), "SM": (2, 1)}[prop]
                np.testing.assert_array_equal(t, tj)
                np.testing.assert_allclose(y, [float(r[column])*multiplier for r in jan],
                                           rtol=0, atol=1e-9)
            if prop == "DH" and "at 0 K" not in d["comments"]:
                raise ValueError("NBS increment must declare the same-phase 0 K reference.")
            data[prop] = (t, y)
            append(source, prop, t, y)
        if source == "Cox (CODATA)":
            t, g = data["GM"]
            for k in ("HM", "SM"):
                np.testing.assert_array_equal(t, data[k][0])
            # Verify the repository's rounded GM is consistent with its H and S.
            np.testing.assert_allclose(g, np.asarray(data["HM"][1])-np.asarray(t)*data["SM"][1],
                                       rtol=0, atol=3.)
    return rows


def comparison(raw, prop, h298):
    if prop == "DH":
        return raw["HM"]  # The analytic same-phase H(0+) limit is exactly zero.
    return raw[prop] - h298 if prop in ("HM", "GM") else raw[prop]


def report(out, rows, curves, metrics, calibration=None):
    import matplotlib.pyplot as plt

    calibrated = calibration is not None
    title = "Graphite: enthalpy-reference calibration" if calibrated else "Graphite: pre-calibration energy review"
    stage = "Calibrated export (overlaps baseline)" if calibrated else "Exported baseline"
    figures = []
    for key, (label, units) in PROPERTIES.items():
        fig, (ax, rx) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
        try:
            for i, (t, predicted) in enumerate(curves[key]):
                ax.plot(t, predicted, color="#285b83", ls="-" if i == 0 else "--",
                        label=stage if i == 0 else "Above Cp fit range")
            for source, marker in (("JANAF (Chase)", "o"), ("NBS Table 4", "^"), ("Cox (CODATA)", "x")):
                subset = [r for r in rows if r["property"] == key and r["source"] == source]
                if not subset:
                    continue
                ax.scatter([r["T_K"] for r in subset], [r["observed"] for r in subset],
                           s=14, marker=marker, label=source)
                supported = [r for r in subset if r["residual"] is not None]
                rx.scatter([r["T_K"] for r in supported], [r["residual"] for r in supported],
                           s=14, marker=marker)
            if key in ("CPM", "DH"):
                ax.set_xscale("symlog", linthresh=1)
                ax.set_yscale("symlog", linthresh=1e-4)
            ax.set_ylabel(f"{label} [{units}]")
            rx.set(xlabel="Temperature [K]", ylabel=f"Model − table [{units}]")
            rx.axhline(0, color=".5", lw=.7)
            for panel in (ax, rx):
                panel.grid(alpha=.2)
            ax.legend()
            png = out / f"{key}.png"
            fig.savefig(png, dpi=135)
            figures.append(f'<img alt="{escape(label)} and residuals" '
                           f'src="data:image/png;base64,{b64encode(png.read_bytes()).decode()}">')
        finally:
            plt.close(fig)
    stats = "".join(
        "<tr>" + "".join(f"<td>{escape(str(r[k]))}</td>" for k in ("source", "property", "scope", "rows"))
        + f"<td>{r['rmse']:.5g}</td><td>{r['bias']:.5g}</td></tr>" for r in metrics["comparisons"]
    )
    parity = "".join(
        f"<tr><td>{key}</td><td>{entry['analytic_vs_export_max_abs']:.4g}</td>"
        f"<td>{entry['XML_max_abs']:.4g}</td></tr>" for key, entry in metrics["export"].items()
    )
    anchor = metrics["raw_baseline_at_298_15_K"]
    if calibrated:
        after = calibration["at_298_15_K"]
        convention = f"""<p>The selected calibration sets H(298.15 K) = 0 and preserves
the analytic S(0⁺) = 0. Only a constant enthalpy shift of
{calibration['delta_H_J_per_mol_C']:.12f} J/mol C is applied; ΔS is exactly zero.
The reloaded XML gives H(298.15 K) = {after['HM']:.3g} J/mol C and
S(298.15 K) = {after['SM']:.8f} J/(mol C·K), versus JANAF's 5.740.
NBS DH uses the calibrated analytic H(0⁺), so it is unchanged. The pre-calibration
curves for H/G were already displayed relative to their own H(298.15 K);
the baseline and corrected curves therefore overlap in the declared comparison references.
The metrics record their maximum differences on the source rows.
No observation weights or numerical optimizer were used.</p>"""
    else:
        convention = f"""<p>No H/S offsets were fitted. The raw baseline uses the
analytic H(0⁺)=S(0⁺)=0 limits. At 298.15 K it gives
H = {anchor['HM']:.8f} J/mol C and S = {anchor['SM']:.8f} J/(mol C·K);
JANAF tabulates H−H(298.15 K) = 0 and S = 5.740 J/(mol C·K). A separate
calibration must decide whether to preserve S(0⁺)=0 or match an absolute
room-temperature entropy.</p>"""
    (out / "report.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>{title}</title><meta name="viewport" content="width=device-width">
<style>body{{font:16px system-ui;max-width:960px;margin:2rem auto;padding:0 1rem}}
img{{max-width:100%}}th,td{{padding:.4rem;border-bottom:1px solid #bbc;text-align:left}}</style>
<h1>{title}</h1>
<p>Unapproved, disposable, graphite only. The five weighted Einstein modes and aT+bT⁴
are frozen from the linked Cp candidate. The registry holds the thermal oscillator sum
(no zero-point term or native THETA). The isolated database was generated by fresh-process
LCRefState at a declared 101325 Pa; no pressure or site-ratio conversion was applied.
</p>{convention}
<h2>Export versus numerical model</h2>
<table><tr><th>Property</th><th>Analytic vs XML max |Δ|</th><th>XML round-trip max |Δ|</th></tr>
{parity}</table>
<h2>Comparison with tabulations</h2>
<p>NBS DH is compared as H(T)−H(0⁺), without evaluating native H at 0 K.
JANAF and Cox H/G are reported relative to H(298.15 K).
JANAF G is derived
from its tabulated −[G−H(298.15 K)]/T column. The 0 K rows have no exported
predictions: XML writes the lower bound as inclusive even though the plugin
uses T &gt; 0. The analytic limit, not either raw XML branch at 0 K, is the reference.
Compilations may share measurements and are not independent validation.
High-temperature overshoot and the low-temperature Cp asymptote remain unresolved.
Carbon SER metadata and interphase/shared-reference effects are not assessed.</p>
<table><tr><th>Source</th><th>Property</th><th>Range</th><th>Rows</th><th>RMSE</th><th>Bias</th></tr>
{stats}</table>{''.join(figures)}
<p>See <code>rows.csv</code>, <code>metrics.json</code>, and <code>manifest.json</code>
for row evidence, parity checks and source hashes.</p></html>
""", encoding="utf-8")


def plot_grids():
    return {
        key: [np.geomspace(1, 300, 280)] if key == "DH" else
        [np.geomspace(1, 3000, 650), np.linspace(3000, 6000, 220)]
        for key in PROPERTIES
    }


def properties_by_temperature(result):
    by_property = defaultdict(dict)
    for row in result["grid"]:
        by_property[row["output"]][row["temperature"]] = row["predicted"]
    return by_property


def plot_curves(exported, h298, ground_h=0.):
    def compare(t, prop):
        raw = {key: values[t] for key, values in exported.items()}
        return raw["HM"] - ground_h if prop == "DH" else comparison(raw, prop, h298)

    return {key: [(ts, [compare(t, key) for t in ts]) for ts in segments]
            for key, segments in plot_grids().items()}


def finish_bundle(out, marker, **lineage):
    files = {p.relative_to(out).as_posix(): {"sha256": _hash(p)}
             for p in sorted(out.rglob("*")) if p.is_file() and p != marker}
    write_json_atomic(out / "manifest.json", {
        "completion_status": "complete", "assessment_status": "unapproved",
        **lineage, "pressure_Pa": PRESSURE, "target": TARGET,
        "normalization_basis": BASIS, "files": files,
        "software_versions": {key: version(key) for key in (
            "libreCalphad", "espei", "pycalphad", "symengine", "sympy", "numpy", "matplotlib")},
    }, allow_nan=False, indent=2)
    if any(_hash(out / key) != entry["sha256"] for key, entry in files.items()):
        raise ValueError("Output hash verification failed.")
    marker.unlink()


def run(cp, datasets, refstates, out):
    import symengine as se
    from pycalphad import Database, variables as v

    candidate, models = frozen_models(cp)
    janaf = cp / "inputs/C-002.txt"
    paths = [datasets / prop / f"C-{prop}-{PHASE}-{ref}.json"
             for ref, props in (("Chase1998", ("CPM", "HM", "SM")),
                                ("Corruccini1960", ("CPM", "DH")),
                                ("Cox1989", ("GM", "HM", "SM"))) for prop in props]
    refs = [refstates / name for name in ("LCRefstates.json", "LCSERparams.json", "refstate.py")]
    sources = [*paths, *refs, janaf, cp / "manifest.json", cp / "candidate/manifest.json",
               cp / "candidate/candidate.json", cp / "source-models.json",
               cp / "physical-parameters.json", Path(__file__), Path(energy.__file__)]
    evidence = {source: _hash(source) for source in sources}
    if any(out.resolve().is_relative_to(root.resolve()) for root in (cp, datasets, refstates)):
        raise ValueError("Output must be outside all source directories.")
    out.mkdir()
    marker = out / ".incomplete"
    marker.touch()
    inputs = out / "inputs"
    inputs.mkdir()
    for source in sources:
        name = "cp-candidate-manifest.json" if source == cp / "candidate/manifest.json" else (
            "cp-run-manifest.json" if source == cp / "manifest.json" else source.name)
        copyfile(source, inputs / name)
        if _hash(inputs / name) != evidence[source]:
            raise ValueError(f"Input changed while staging: {source.name}")
    evaluation = candidate["provenance"]["evaluation"]
    if any(evaluation["synthetic"]):
        raise ValueError("Expected a graphite candidate without synthetic Cp rows.")
    used = defaultdict(dict)
    for t, value, reference in zip(evaluation["temperature"], evaluation["observed_Cp"],
                                   evaluation["reference"], strict=True):
        if "Corruccini" in reference:
            source = "NBS Table 4"
        elif "Chase" in reference:
            source = "JANAF (Chase)"
        else:
            raise ValueError(f"Unexpected source in frozen Cp evidence: {reference}")
        used[source][t] = value
    rows = table_rows(inputs, inputs / janaf.name, used)
    used_rows = [r for r in rows if r["used_in_Cp_fit"]]
    if len(used_rows) != len(evaluation["temperature"]):
        raise ValueError("Frozen Cp fit temperatures did not match the reviewed tables.")
    np.testing.assert_allclose([r["observed"] for r in used_rows],
                               [used[r["source"]][r["T_K"]] for r in used_rows],
                               rtol=0, atol=1e-12)
    db = Database()
    db.elements.add("C")
    db.species.add(v.Species("C"))
    db.add_phase(PHASE, {}, [1])
    db.add_phase_constituents(PHASE, [["C"]])
    write_xml_atomic(inputs / "seed.xml", db)
    write_json_atomic(out / "source-rows.json", rows, allow_nan=False)
    # The worker evaluates raw properties once per grid. Source-specific reference
    # transformations are applied below, not via the Fe increment convention.
    write_json_atomic(out / "observations.json", [], allow_nan=False)
    grids = plot_grids()
    grid = sorted({0.001, T_REF, 9999.999, *(r["T_K"] for r in rows if r["T_K"] > 0),
                   *(float(t) for segments in grids.values() for segment in segments for t in segment)})
    spec = dict(TARGET, element="C", components=["C"], pressure=PRESSURE,
                stable_symbol="GHSERCC", grid=grid)
    registry = _read_json(inputs / "LCRefstates.json")
    if {"C", f"C-{PHASE}"} & registry.keys():
        raise ValueError("A carbon registry entry already exists; comparison scope would change.")
    # Raw grid only: no observations enter ESPEI and no generic increment reader is used.
    result = _stage(out / "baseline", models, registry,
                    (inputs / "LCSERparams.json").read_bytes(),
                    (inputs / "refstate.py").read_bytes(), spec)
    loaded = Database(out / "baseline/database.xml")
    records = loaded._parameters.all()
    if (len(records) != 1 or records[0]["parameter_type"] != "G"
            or records[0]["phase_name"] != PHASE or records[0]["parameter_order"] != 0
            or records[0]["constituent_array"] != ((v.Species("C"),),)
            or records[0]["parameter"].free_symbols != {se.Symbol("GGRAC")}
            or float(records[0]["parameter"].subs({se.Symbol("GGRAC"): 1.})) != 1.
            or any(float(loaded.symbols[k].subs({v.T: t})) != 0.
                   for k in ("GHSERCC", "GGRAC") for t in (-1., WINDOW[1]))):
        raise ValueError("Unexpected native record or raw graphite mask after XML.")
    expected = analytic_properties(grid, models)
    exported = {}
    parity = {}
    for key, values in expected.items():
        actual = np.array([r["predicted"] for r in result["grid"] if r["output"] == key])
        np.testing.assert_allclose(actual, values, rtol=1e-10, atol=1e-9)
        exported[key] = dict(zip(grid, actual, strict=True))
        xml = result["roundtrip"]["by_output"][key]["max_absolute_difference"]
        if xml > 1e-8:
            raise ValueError(f"Unexpected {key} XML round-trip discrepancy: {xml}.")
        parity[key] = {"analytic_vs_export_max_abs": float(max(abs(actual-values))),
                       "XML_max_abs": xml, "points": len(grid)}
    tf, saved = np.asarray(evaluation["temperature"]), np.asarray(candidate["predictions"])
    actual = np.array([exported["CPM"][t] if t > 0 else 0. for t in tf])
    np.testing.assert_allclose(actual, saved, rtol=1e-10, atol=1e-9)
    raw_anchor = {key: values[T_REF] for key, values in exported.items()}
    h298 = raw_anchor["HM"]
    by_scope = defaultdict(list)
    for row in rows:
        t, prop = row["T_K"], row["property"]
        predicted = comparison({k: values[t] for k, values in exported.items()}, prop, h298) if t else None
        row["predicted"] = predicted
        row["residual"] = None if predicted is None else predicted - row["observed"]
        if predicted is not None:
            by_scope[row["source"], prop, row["scope"]].append(row["residual"])
    metrics = {"export": parity, "native_XML_mask_at_10000_K": "zero fallback",
               "XML_at_0_K": "lower bound serialized inclusive; no property evaluated",
               "saved_Cp_max_abs_positive_observations": float(max(abs(actual[tf > 0]-saved[tf > 0]))),
               "raw_baseline_at_298_15_K": raw_anchor, "comparisons": [
                   dict(source=s, property=p, scope=c, rows=len(errors),
                        rmse=float(np.sqrt(np.mean(np.square(errors)))), bias=float(np.mean(errors)))
                   for (s, p, c), errors in sorted(by_scope.items())]}
    curves = plot_curves(exported, h298)
    with (out / "rows.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json_atomic(out / "metrics.json", metrics, allow_nan=False, indent=2)
    report(out, rows, curves, metrics)
    verify_bundle(cp)
    if any(_hash(path) != digest for path, digest in evidence.items()):
        raise ValueError("A source input changed during review.")
    finish_bundle(out, marker, role="graphite_energy_precalibration_baseline",
                  Cp_candidate=cp.name, Cp_manifest_sha256=evidence[cp / "manifest.json"])


def calibrate(baseline, out):
    """Fix the 298.15 K enthalpy zero without changing the ground-state entropy."""
    manifest_path = baseline / "manifest.json"
    ancestor_hash = _hash(manifest_path)
    manifest = verify_bundle(baseline)
    required = {"baseline/specification.json", "baseline/models.json",
                "baseline/evaluation.json", "baseline/database.xml", "source-rows.json",
                "inputs/LCRefstates.json", "inputs/LCSERparams.json",
                "inputs/refstate.py", "inputs/seed.xml"}
    if (manifest.get("role") != "graphite_energy_precalibration_baseline"
            or manifest.get("target") != TARGET or manifest.get("pressure_Pa") != PRESSURE
            or manifest.get("normalization_basis") != BASIS
            or not required.issubset(manifest["files"])):
        raise ValueError("Expected a verified graphite pre-calibration baseline.")
    source_stage = baseline / "baseline"
    spec = _read_json(source_stage / "specification.json")
    models = _read_json(source_stage / "models.json")
    initial = _read_json(source_stage / "evaluation.json")
    if set(models) != {"weighted_einstein", "symbolic"}:
        raise ValueError("Expected the baseline's thermal terms and no existing offsets.")
    before = properties_by_temperature(initial)
    h298 = before["HM"][T_REF]
    delta_h = -h298
    models["offset"] = {"HM": [delta_h], "SM": [0.]}
    if out.resolve().is_relative_to(baseline.resolve()):
        raise ValueError("Calibration output must be separate from the baseline.")
    out.mkdir()
    marker = out / ".incomplete"
    marker.touch()
    inputs = out / "inputs"
    inputs.mkdir()
    copyfile(manifest_path, inputs / "baseline-manifest.json")
    copyfile(__file__, inputs / "calibration-driver.py")
    copyfile(energy.__file__, inputs / "calibration-energy.py")
    for name, evidence in manifest["files"].items():
        if name.startswith("inputs/"):
            copyfile(baseline / name, out / name)
            if _hash(out / name) != evidence["sha256"]:
                raise ValueError(f"Baseline input changed during staging: {name}")
    write_json_atomic(out / "observations.json", [], allow_nan=False)
    corrected = _stage(
        out / "corrected", models, _read_json(inputs / "LCRefstates.json"),
        (inputs / "LCSERparams.json").read_bytes(), (inputs / "refstate.py").read_bytes(),
        spec,
    )
    from pycalphad import Database
    from libreCalphad.databases.endmember_implementation import verify_implementation_roundtrip

    # Only GHSERCC should differ from the verified baseline in the stored trial.
    original_db = Database(source_stage / "database.xml")
    corrected_db = Database(out / "corrected/database.xml")
    original_db.symbols["GHSERCC"] = corrected_db.symbols["GHSERCC"]
    preservation = verify_implementation_roundtrip(original_db, corrected_db, relative_tolerance=0.)
    after = properties_by_temperature(corrected)
    analytic_grid = analytic_properties(spec["grid"], models)
    parity = {}
    for key, previous in before.items():
        expected = np.array(list(previous.values()))
        if key in ("GM", "HM"):
            expected += delta_h
        actual = np.array([after[key][t] for t in previous])
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-8)
        xml = corrected["roundtrip"]["by_output"][key]["max_absolute_difference"]
        if xml > 1e-8:
            raise ValueError(f"Corrected {key} XML round-trip discrepancy: {xml}.")
        analytic = analytic_grid[key]
        if key in ("GM", "HM"):
            analytic += delta_h
        np.testing.assert_allclose(actual, analytic, rtol=1e-10, atol=1e-8)
        parity[key] = {"analytic_vs_export_max_abs": float(max(abs(actual-analytic))),
                       "XML_max_abs": xml, "points": len(previous),
                       "constant_shift_max_abs_error": float(max(abs(actual-expected)))}
    anchor = {key: values[T_REF] for key, values in after.items()}
    if abs(anchor["HM"]) > 1e-8:
        raise ValueError("The calibrated XML does not reproduce the enthalpy zero.")
    rows = _read_json(baseline / "source-rows.json")
    grouped = defaultdict(list)
    maximum = defaultdict(float)
    for row in rows:
        t, key = row["T_K"], row["property"]
        previous = predicted = None
        if t > 0:
            previous = comparison({k: values[t] for k, values in before.items()}, key, h298)
            predicted = (after["HM"][t] - delta_h if key == "DH" else after[key][t])
            maximum[key] = max(maximum[key], abs(predicted - previous))
            grouped[row["source"], key, row["scope"]].append(predicted - row["observed"])
        row.update(baseline_in_comparison_reference=previous, predicted=predicted,
                   residual=None if predicted is None else predicted - row["observed"])
    if max(maximum.values()) > 1e-8:
        raise ValueError("Calibration changed predictions in the common comparison references.")
    metrics = {
        "export": parity, "raw_baseline_at_298_15_K": {k: v[T_REF] for k, v in before.items()},
        "comparisons": [
            dict(source=s, property=p, scope=c, rows=len(errors),
                 rmse=float(np.sqrt(np.mean(np.square(errors)))), bias=float(np.mean(errors)))
            for (s, p, c), errors in sorted(grouped.items())
        ],
    }
    calibration = {
        "method": "exact enthalpy reference shift, no entropy adjustment",
        "delta_H_J_per_mol_C": delta_h, "delta_S_J_per_mol_C_K": 0.,
        "at_298_15_K": anchor, "analytic_H_0_limit_J_per_mol_C": delta_h,
        "analytic_S_0_limit_J_per_mol_C_K": 0.,
        "max_change_in_common_comparison_references": dict(maximum),
        "stored_baseline_comparison_except_GHSERCC": preservation,
    }
    with (out / "rows.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json_atomic(out / "metrics.json", {**metrics, "calibration": calibration},
                      allow_nan=False, indent=2)
    report(out, rows, plot_curves(after, 0., delta_h), metrics, calibration)
    verify_bundle(baseline)
    if _hash(manifest_path) != ancestor_hash:
        raise ValueError("The source baseline manifest changed during calibration.")
    finish_bundle(out, marker, role="graphite_energy_enthalpy_reference_candidate",
                  baseline=baseline.name, baseline_manifest_sha256=ancestor_hash,
                  Cp_candidate=manifest["Cp_candidate"],
                  Cp_manifest_sha256=manifest["Cp_manifest_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cp-candidate", type=Path)
    mode.add_argument("--calibrate-enthalpy-reference", type=Path, metavar="BASELINE",
                      help="set H(298.15 K)=0 and keep S(0+)=0, from a verified baseline")
    parser.add_argument("--datasets", type=Path, help="GRAPHITE_A9 dataset directory")
    parser.add_argument("--refstates", type=Path, help="companion registry/plugin directory")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--trusted-inputs", action="store_true", help="allow the supplied plugin code")
    args = parser.parse_args()
    if not args.trusted_inputs:
        parser.error("--trusted-inputs is required for disposable plugin generation")
    if args.calibrate_enthalpy_reference:
        if args.datasets or args.refstates:
            parser.error("calibration uses only the baseline's frozen inputs")
        calibrate(args.calibrate_enthalpy_reference, args.output_dir)
    else:
        if not args.datasets or not args.refstates:
            parser.error("baseline generation requires --datasets and --refstates")
        run(args.cp_candidate, args.datasets, args.refstates, args.output_dir)


if __name__ == "__main__":
    main()
