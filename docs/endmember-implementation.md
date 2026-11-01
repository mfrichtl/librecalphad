# Implementing staged fits in a full database copy

Implementation is separate from fitting, thermochemical offset calibration,
scientific acceptance, and live promotion. The functions below produce **new review
outputs**, not changes to the assessment or companion registry. A completed bundle
does not approve a fit, resolve reference conventions, or accept export errors.

## Layers and current scope

The reusable transfer layer is
`libreCalphad.databases.endmember_implementation`:

- `EndmemberImplementationPlan` identifies a target by phase and **ordered
  sublattice constituent array**, with explicit site ratios, parameter types,
  symbol names, registry keys, normalization, reference convention, and review reason.
- `inspect_endmember_symbol_impact(seed, generated, *, plan)` inventories potential
  effects through direct and transitive symbol references, without changing either
  database. It does not calculate those consumers' thermodynamic changes.
- `apply_endmember_implementation(seed, generated, *, plan, registry,
  generated_registry, acknowledge_shared_symbols=False)` returns a detached database
  copy, registry copy, and evidence. It never mutates the supplied objects or writes
  files. One selected direct order-zero record per declared parameter type is copied
  from the generated database. Duplicate/nonzero-order selected records, incompatible
  phase hints/site ratios, missing registry/symbol entries, unresolved/cyclic
  dependencies, and nonfinite Gibbs values are refused.
- `verify_implementation_roundtrip(expected, reloaded)` checks **all** stored
  parameters, symbols, and metadata after serialization. Expressions use the audit
  `representation_normalized` convention, relative tolerance `1e-8`, no absolute
  tolerance. Representation transfer is not algebraic or thermodynamic parity.
  The check accepts explicit `relative_tolerance` overrides, including zero; the
  unary runner exposes this as `xml_relative_tolerance` and records the effective
  tolerance. Masks, exponents, and Piecewise priority remain exact.

There are no Fe names, unary registry-key rules, implicit reference phases, or
normalization multipliers in the transfer core. `AL:NI` and `NI:AL` are distinct;
vacancy and compound-species labels remain intact. Compound and unary transfer are
tested independently. Parameter and registry generation belong to a producer,
not to this copying layer. Producers must supply trustworthy, coordinated generated
records/resources and declare their supported physics. The core cannot prove that
arbitrary caller-supplied records implement a fitted model correctly.

The **first producer** is `libreCalphad.fitting.unary_implementation`, consuming
the saved [stable-unary thermochemical trials](thermochemical-trials.md). BCC Fe is
the first test case, not a hard-coded target in the API. This producer supports the
same narrow stable-unary models/basis as those trials (one non-vacancy atom per
formula). It can implement the selected unary endmember in a **multicomponent
phase/database**. Nonstable unary fits, compound trial generation, ordered/disordered
coupling, and arbitrary fitting formats require separate producers; they are not
silently interpreted as unary Fe fits. Unsupported Debye/two-state contributions
remain refused. All BCC Xiong fits must retain fixed `p=0.37`, and existing magnetic
activation/structure hints must be compatible. Phase-wide hints are never changed.

## BCC Fe example: plan, then implement for review

Use explicit input paths; the seed is the full assessment **XML** database, not the
disposable unary trial database. The registry is the caller-selected current full
registry. The trusted plugin and SER resource come from the hash-verified selected
trial. The following is an invocation example, **not authorization to run on live
inputs or approval of the historical BCC fit**:

```python
from libreCalphad.fitting.unary_implementation import (
    plan_unary_trial_implementation,
    run_unary_trial_implementation,
)

trial = "/path/to/candidate-results/fe-bcc-thermo-003"
reason = "Review the selected BCC Fe implementation in the full assessment"

plan = plan_unary_trial_implementation(
    trial,
    stage="corrected",  # Explicitly select baseline or offset-corrected models.
    review_reason=reason,
    acknowledge_nonconverged=True,
)
print(plan.to_dict())  # No files written; no plugin discovery or database generation.

report = run_unary_trial_implementation(
    trial,
    stage="corrected",
    seed_database="/path/to/full-assessment.xml",
    registry_file="/path/to/librecalphad-refstates/LCRefstates.json",
    output_directory="/path/to/implementation-results/fe-bcc-001",
    review_reason=reason,
    trusted_inputs=True,
    acknowledge_nonconverged=True,
    acknowledge_shared_symbols=False,
)
```

All output paths must be new, with an existing parent, outside the source trial.
The source trial needs a complete manifest and no `.incomplete` marker; every
listed artifact hash/path is checked, including files not used for generation.
Historical Markdown and current HTML trial reports are both usable; neither bundle
is rewritten. Hash verification provides integrity, not authenticity or a sandbox.
Plugin source and symbolic inputs must be trusted. Imports are inert; scientific
dependencies and plugins load only when the relevant operation is invoked.

The selected model definitions are reconstructed from named candidate coefficients
plus the named affine offsets, then checked against the saved stage and registry.
Optimizer indices/caches are not thermodynamic coefficients. Corrected stages
require rank-two calibration. Non-converged candidates need a **new explicit
implementation acknowledgment**; acknowledging the earlier trial is not sufficient.
Candidate convergence/status is preserved, never converted into approval.

## Scoped generation and preservation

1. Snapshot the full seed and registry, the selected trial evidence, and its
   manifest. Establish that the selected phase/configuration/site ratios exist in
   the full seed. Require SER metadata for the actual element, rather than silently
   inventing a reference convention through a fallback.
2. Build a disposable unary seed using that target's phase hints, site ratios,
   native records, and SER metadata. Regenerate the selected models through the
   copied LCRefState plugin in a **fresh process**, with discovery restricted to that
   plugin. ESPEI assigns the reference with an empty fitting dataset collection.
   No Cp fitting, offset fitting, or full-assessment ESPEI fitting occurs.
3. Transfer only the explicit generated unary `G`/native records and stable/phase
   symbols into the full copy. The LCRefState/ESPEI-authored records are transferred;
   there is no alternate direct unary Gibbs integration/writer. Copy only the bare
   stable-element registry entry and its stable-phase alias into the current
   registry copy. Do not transplant an entire unary trial database or old registry.
4. Preserve all unselected raw records (including mixing parameters), species,
   elements, phase definitions/hints, SER, references, and other symbols/registry
   entries. Unsupported target contributions and duplicate native records require
   review rather than silent deletion. Explicit absent-type requirements refuse
   existing contributions; they do not authorize deleting them.
5. Evaluate Cp/G/H/S for the selected endmember in the full seed, isolated generated
   reference, implemented full copy, and reloaded XML. Use the saved stage's explicit
   grid/pressure, including its branch probes, with pycalphad's per-mole-of-atoms
   values and no conversion. The evaluation copy is reduced to the target unary
   configuration; the stored full phase and mixing records are not reduced.
6. Compare regenerated values with the saved stage, and implemented Cp with the
   saved fitted-Cp grid. Keep existing mismatches visible. Check all database
   records/metadata after XML, then save a strict-JSON summary and offline HTML
   report with four embedded Cp/G/H/S comparison plots.

Changing `GHSERFE`, for example, may change unselected unary/compound/alloy energies
through aliases **even when their raw records remain identical**. The adapter saves
`symbol-impact.json` before applying the transfer. If there are unselected consumers,
the default refuses application and leaves a partial bundle. Review that inventory
and, if appropriate, rerun into a **different new directory** with
`acknowledge_shared_symbols=True`. This acknowledges potential shared effects for
review, not physical validity, interphase agreement, or promotion. The inventory
follows both seed/generated symbol graphs and labels consumers `not_checked`.

The generic core can be used repeatedly with explicitly supplied producers/plans;
reapplying the same generated records does not add duplicate parameters. This
version orchestrates one unary stage at a time. Multi-fit conflict resolution and
multi-phase/formation calibration are not inferred or implemented.

## Output and interpretation

- `database.xml` and `LCRefstates.json`: the coordinated full review outputs.
- `inputs/`: full input snapshots, selected-stage evidence, source definitions,
  candidate/trial/offset/Cp evidence, source manifest, and generated isolation seed.
- `generation/`: copied plugin/registry/unchanged SER, generated models/database,
  specification, log, and fresh binding/XML evaluation evidence.
- `plan.json`, `symbol-impact.json`, `evaluation.json`, `Cp-comparison.json`, and
  `implementation.json`: exact scope, consumer inventory, predictions, preserved
  source limitations, per-property discrepancies, all-record XML checks, and hashes.
- `report.html`: escaped dynamic text, inline styles, no JavaScript/remote assets,
  all four PNGs embedded. Standalone plot files are retained as well.
- `manifest.json`: last-written completion record, hashes for all artifacts,
  software versions. A complete bundle also requires no `.incomplete` marker.

Failures preserve partial evidence and never overwrite existing destinations.
Inputs and source-trial hashes are rechecked before completion. Plot, rendering,
serialization, generation, or concurrent input-change failures leave the marker
and no completion manifest. Generated bundles are not source inputs and should not
be committed automatically.

Numerical maxima are descriptive, separated by property/units; no acceptance
threshold is inferred. Existing magnetic/melting export discrepancies, candidate
non-convergence, measurement normalization, H/S reference conventions, and SER
disagreements remain visible and unresolved. Experimental agreement is inherited
evidence from the selected trial, **not a new experimental fit or validation**.
Consumer/alloy/interphase thermodynamics are not validated merely by preserving
records or matching the selected unary endpoint. There is still **no live promotion
command**; registry/database installation needs separate explicit approval.
