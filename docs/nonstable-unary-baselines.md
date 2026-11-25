# Nonstable unary baseline generation

`libreCalphad.fitting.unary_baseline.run_nonstable_unary_baseline` generates a
**disposable, unapproved baseline**, including native two-state GD. It does not
select thermochemical observations, fit/apply offsets, recalculate melting
continuity, implement a fit, or change live inputs. Completion does not establish
Cp parity or readiness for calibration.

The existing [stable-unary offset trial](thermochemical-trials.md) remains separate
and continues to reject nonstable targets and two-state models. The
[in-memory preparation/evaluator](thermochemical-trials.md#fixed-two-state-energy-baseline-in-memory)
is also available independently.

## Explicit Python request

All paths are caller-selected; relative paths use the current working directory.
Example for an already selected FCC Fe Cp candidate:

```python
from libreCalphad.fitting.unary_baseline import run_nonstable_unary_baseline

report = run_nonstable_unary_baseline({
    "candidate_directory": "/path/to/cp-handoff/cp-candidate",
    "models_file": "/path/to/cp-handoff/source-models.json",
    "registry_file": "/path/to/librecalphad-refstates/LCRefstates.json",
    "ser_file": "/path/to/librecalphad-refstates/LCSERparams.json",
    "plugin_source": "/path/to/librecalphad-refstates/refstate.py",
    "seed_database": "/path/to/review-inputs/unary-seed.xml",
    "target": {
        "reference_role": "nonstable", "element": "FE", "phase": "FCC_A1",
        "configuration": ["FE", "VA"], "components": ["FE", "VA"],
        "site_ratios": [1, 1], "registry_key": "FE-FCC_A1",
        "phase_symbol": "GFCCFE", "stable_phase": "BCC_A2",
        "stable_symbol": "GHSERFE",
    },
    "reset_offsets": True,
    "normalization_basis": "the exact basis declaration saved in the candidate",
    "reference_convention": "explicit provisional H/S convention for this review",
    "review_reason": "Inspect the selected Cp export before energy calibration",
    "grid": [300.0, 800.0, 1500.0],  # choose boundary/coverage probes explicitly
    "pressure": 101325.0,
    "xml_relative_tolerance": 1e-8,
    "trusted_inputs": True,
    # "acknowledge_nonconverged": True,  # required only for that candidate outcome
}, "/path/to/new-results/fcc-baseline-001")
```

There is no FCC CLI or automatic live assessment run. Imports are lightweight;
generation starts only when the function is called. The selected plugin source
and symbolic expressions must be trusted executable inputs. Isolation is **not a
sandbox**. No unrelated installed reference plugin is discovered/imported by the
worker's ESPEI reference-state loading.

## Input and scope requirements

- Supply a complete, hash-verified Cp review bundle and the original definitions
  under the selected phase key, **not** the fixed/reset `energy-models.json`.
  Definitions and named coefficient coverage must match. Saved Cp predictions are
  reconstructed on all saved objective rows (including synthetic and T=0 rows),
  with relative tolerance `1e-12` and zero absolute tolerance. This consistency
  check preserves the fitter's existing Cp evaluation behavior; it is not
  independent physical validation.
- `normalization_basis` must match the candidate's declaration exactly. No unit,
  molar/site-ratio conversion or compatibility with pycalphad's per-mole-of-atoms
  basis is inferred. Reference conventions remain caller declarations.
- The target must explicitly identify a distinct stable phase, the conventional
  ESPEI stable/phase symbols, and the `ELEMENT-PHASE` registry key. The selected
  ordered configuration has exactly one non-vacancy atom per formula. Compound,
  alloy, and multi-phase calibration are outside this producer's scope.
- Use an explicitly reviewed **unary-element seed** (element plus VA), with the
  selected phase strictly unary and matching its declared site ratios. Other
  phases/records may be present. Require the distinct stable phase, existing
  stable symbol, `GHSERVA=0`, and loaded SER entries; ESPEI may not silently add
  missing stable/reference content. The registry must already contain the bare
  stable element model and its declared stable-phase alias to `GHSER...`.
- Supported exports are Einstein, Xiong, symbolic Cp, melt, affine offsets, and
  two-state. Others, including Debye, are rejected rather than dropped. Explicit
  ordered symbolic bounds may have numeric signed-infinite endpoints; strings
  and strict-JSON bound tags are not decoded into configuration bounds.
  If the original Cp recipe omitted symbolic bounds, explicitly set
  `default_symbolic_export_window: [0, 10000]` to limit only those terms in
  the staged Gibbs builder. The original fit uses its unchanged default Cp
  range; the declared export window is recorded separately. Probe both sides
  of its upper endpoint: this does not establish parity there or beyond it.
  If candidate provenance declares site ratios, they must match the request.
- Existing magnetic hints must match the selected Xiong model. Undeclared native
  contributions, duplicate/nonzero-order native parameters, and ambiguous target
  G records fail instead of being silently deleted or summed.
- The required boolean `reset_offsets` uses
  `prepare_fixed_energy_models`: reset only present affine offsets, cached
  increments, and melt-reference constants, recording their prior values. With
  `False`, keep saved values. Either way, every Cp coefficient stays fixed. Zero
  melt constants remain placeholders, not recalculated continuity values.
- Use a new output directory with an existing parent, outside the candidate.
  Inputs are rechecked before completion. Failures retain `.incomplete` and partial
  evidence. Existing directories and completed bundles are never overwritten.

## Generation and preservation

1. Copy the explicitly supplied plugin, registry, SER, and seed inputs. Stage
   **only** the selected nonstable registry key; keep the bare stable model and
   all other keys/aliases unchanged. The selected registry model excludes the
   two-state dictionary and increment caches: the Gibbs difference is exported
   **only as native GD**, never additionally integrated into residual Gibbs.
2. Run ESPEI in a fresh process using only the staged LCRefState entry point and
   verify its path and runtime bindings. Use an empty dataset collection; no
   regression or offset fitting is performed.
3. Replace only selected order-zero G/native records and the selected phase
   reference symbol in a detached seed. Preserve GHSER, phase definitions/hints,
   SER, unselected symbols, and all unselected stored records exactly before XML.
   ESPEI assigns the unary G through LCRefState; there is no direct Gibbs writer.
4. Inventory direct/transitive consumers of the changed phase symbol. Preserved
   record structures do not establish unchanged consumer thermodynamics. This
   baseline does not acknowledge shared effects for subsequent implementation.
5. Evaluate G/H/S/Cp on the explicit positive-temperature grid before and after
   XML, retain both sets of values, and check **all stored database content** after
   XML with the recorded representation-normalized tolerance (default `1e-8`,
   zero absolute tolerance). Report that structural check separately from
   thermodynamic differences and scientific acceptance.

The native GD window and equal-degeneracy formula remain unchanged. Grid values
at or beyond masks are descriptive pycalphad evaluations, not proof of valid
extrapolation. Native/fitter gas constants, magnetic formulas, melting behavior,
normalization, and numerical precision can differ; discrepancies remain visible.
No T=0 energy limit, automatic boundary probes, or finite penalties are inferred.
Do not infer Cp parity from successful generation or XML preservation.

## Review bundle and next gate

- `inputs/`, `candidate.json`: raw source copies/hashes and selected Cp snapshot.
- `observations.json`: explicitly empty; no experimental data selected.
- `baseline/`: full fixed models, specification, disposable plugin resources,
  native seed, generated XML, generation log, pre/post-XML property evidence,
  scoped preservation checks, and shared-symbol inventory.
- `Cp-comparison.json`: generated-minus-fitted Cp on the supplied grid, not a pass.
- `baseline.json`: mode, candidate status, resets, provenance/code hashes,
  preservation/round-trip diagnostics, and unresolved checks. Always reports
  `offset_status="not_fitted"` and `ready_for_calibration=False`.
- Seven standalone PNGs and `report.html` with escaped text, inline styles, and
  all PNGs embedded. Missing observation categories show explicit placeholders.
- `manifest.json`: hashes every artifact; completion requires no `.incomplete`.

No `offset-fit.json`, corrected stage, or offset-trial `trial.json` is produced.
This bundle is not an input to the current stable-unary implementation/integration
producer, and is not a fitted Gibbs candidate or dictionary-integration promotion.
There is no automatic candidate pruning; retain required Cp provenance under the
[candidate retention policy](candidate-fitting.md#candidate-artifact-retention).

**Next gate:** review melting continuity and fitted/native Cp parity before selecting
thermochemical observations, reference mappings, scales, and weights for a
separately authorized energy/entropy calibration. H/S and SER conventions,
normalization, interphase/alloy effects, and scientific acceptance remain unresolved.

### TODO: Improve the solid/melt transition

Investigate and improve the fitted-versus-exported changeover as a separate
scientific/code change. The unapproved FCC `fe-fcc-baseline-001` review found a
Cp export discrepancy of approximately **1.436 J/(mol K) at 1811 K**, and
**0.765 J/(mol K) at 1811.001 K**. These sampled differences are evidence of a
parity problem, not an acceptance tolerance or proof of its cause.

- Establish whether the intended changeover is a continuous continuation of one
  phase's model or an actual solid/liquid phase transition. Declare the required
  G/H/S matching or latent-heat behavior; do not assume Cp must be continuous or
  introduce arbitrary smoothing.
- Inventory symbolic, Einstein, magnetic, and two-state contributions on both
  sides. Reconcile fitter melt masks with the native terms retained by pycalphad,
  including temperature-dependent two-state Gibbs differences, gas constants,
  normalization, and exact-boundary inclusion. Avoid omissions/double counting.
- Recalculate melt-reference H/S constants from the complete solid model under
  the declared convention. Preserve the selected Cp coefficients; do not use new
  affine offsets to hide Cp-shape or export errors.
- Add independent G/H/S/Cp checks immediately below, at, and above the boundary,
  including derivative identities within each branch, isolated unary/compound
  native fixtures, and XML round-trip coverage. Distinguish boundary behavior,
  export parity, serialization preservation, and physical validity.
- Review new disposable outputs before energy-offset calibration. Preserve the
  existing objective, optimizer defaults, melting cutoff/synthetic targets,
  completed bundles, and live inputs unless a separate change is authorized. Do
  not automatically refit Cp, promote results, or reconcile SER/reference anchors.
