# Implementing staged fits in a full database copy

Implementation is separate from fitting, thermochemical offset calibration,
scientific acceptance, and live promotion. The functions below produce **new review
outputs**, not changes to the assessment or companion registry. A completed bundle
does not approve a fit, resolve reference conventions, or accept export errors.

The [candidate retention policy](candidate-fitting.md#candidate-artifact-retention)
applies to upstream Cp/Gibbs fitting histories, not these implementation/review
outputs. Preserve any older candidate/trial dependency needed by a retained
implementation until safe archival/consolidation is verified. Generating an
implementation or preview does not trigger promotion cleanup or prune inputs.

## Layers and current scope

The reusable transfer layer is
`libreCalphad.databases.endmember_implementation`:

- `EndmemberImplementationPlan` identifies a target by phase and **ordered
  sublattice constituent array**, with explicit site ratios, parameter types,
  symbol names, registry keys, normalization, reference convention, and review reason.
- `inspect_endmember_symbol_impact(seed, generated, *, plan)` inventories potential
  effects through direct and transitive symbol references, without changing either
  database. It does not calculate those consumers' thermodynamic changes.
- `preview_endmember_implementation` builds a detached **hypothetical** copy for
  inspection, without acknowledging shared-symbol effects. It uses the same scoped
  transfer checks but does not authorize implementation, installation, or promotion.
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

trial = "libreCalphad/databases/LC-steels_validation/FE/fe-bcc-thermo-003"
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

## Experimental context and effects on other endmembers

### Combined all-phase energy review

For all elemental and compound assessments, perform the energy checks in **one
read-only step and one report**, not separate shared-reference, single-phase,
and interphase reviews. For a post-fit review, use the same declared baseline
and corrected database copies throughout. Inventory shared-reference consumers
and show the effect on their properties alongside the experimental comparisons.

- **Cover every phase in the declared assessment scope**, not just the fitted
  phase or phases that consume a changed symbol. List every available
  thermochemical quantity and dataset in scope: G, H, S, same-phase increments,
  interphase differences, and formation quantities where supplied. Include Cp
  alongside the energy and entropy checks without mixing their units or residuals.
- **Show predictions, observations, and residuals** for each mapped phase and
  property or phase comparison. Use the observation temperatures and explicit
  endmember selections, signs, units, molar bases, and reference conventions.
  Plot baseline and corrected predictions as distinct lines and experimental
  observations as unconnected points on every comparison figure. Plot
  predicted-minus-observed residuals as points for both. Keep changes from the
  baseline, shared-symbol inventory, and export/XML discrepancies distinct from
  experimental residuals. Summarize by phase or phase comparison, property,
  and source; do not pool unlike quantities.
- **Make gaps visible.** Include phases, properties, and sources with no
  comparable data, unsupported evaluations, or unresolved mappings. Mark them
  `not_checked` or unavailable with the reason; do not infer reference
  conventions or count missing comparisons as passes.

This is a reporting requirement, not a new command or an expanded selection
rule in the existing context reader. Its output may supply part of the
all-phase report, but its default scope alone does not establish full coverage.
The report does not refit coefficients, approve shared effects, or authorize
implementation or live changes.

### Existing context reader

The optional context review in `libreCalphad.fitting.implementation_context`
expands selection to **every supplied dataset whose phase list includes the selected
phase or a phase identified in the shared-symbol consumer inventory**. For BCC Fe,
that includes FCC/BCC difference tables and GAS tables if GAS refers to `GHSERFE`.
Comparator-only phases are also evaluated as required by explicitly mapped tables.
This is read-only context: no Cp/offset fitting or coefficient changes use these data.

Use `context_datasets_directory` and `context_configuration` together when calling
`run_unary_trial_implementation`. There is no implicit dataset-tree discovery. The
configuration declares a common measurement normalization, named endmember endpoints
(ordered constituents, site ratios, and calculation components), and comparisons.
Single-phase tables also need an explicit comparison/reference convention. All
calculations use pycalphad per mole atoms, without inferred unit/basis conversions.

For example, the following **declares**, rather than deduces, one possible DH
convention. Confirm it against the source before using it scientifically:

```python
context = {
    "normalization_basis": "Measurements declared per mole atoms; no conversion",
    "endmembers": {
        "bcc_fe": {
            "target": {"phase": "BCC_A2", "constituent_array": [["FE"], ["VA"]]},
            "site_ratios": [1, 3], "components": ["FE", "VA"],
        },
        "fcc_fe": {
            "target": {"phase": "FCC_A1", "constituent_array": [["FE"], ["VA"]]},
            "site_ratios": [1, 1], "components": ["FE", "VA"],
        },
        "gas_fe": {
            "target": {"phase": "GAS", "constituent_array": [["FE"]]},
            "site_ratios": [1], "components": ["FE"],
        },
    },
    "comparisons": [
        {
            "id": "bcc_to_fcc_enthalpy",
            "dataset_phases": ["BCC_A2", "FCC_A1"],
            "dataset_components": ["FE", "VA"],
            "dataset_output": "DH-BCC_A2-FCC_A1",
            "solver_endmember": "bcc_fe", "property": "HM",
            "terms": [{"endmember": "fcc_fe", "coefficient": 1},
                      {"endmember": "bcc_fe", "coefficient": -1}],
            "reference_convention": "Declared H_FCC(T,P)-H_BCC(T,P); verify source",
        },
        {
            "id": "gas_enthalpy", "dataset_phases": ["GAS"],
            "dataset_components": ["FE"], "dataset_output": "HM",
            "solver_endmember": "gas_fe", "property": "HM",
            "terms": [{"endmember": "gas_fe", "coefficient": 1}],
            "reference_convention": "Declared fixed enthalpy zero; verify source",
        },
    ],
}

preview = run_unary_trial_implementation(
    trial, stage="corrected",
    seed_database="/path/to/full-assessment.xml",
    registry_file="/path/to/librecalphad-refstates/LCRefstates.json",
    output_directory="/path/to/implementation-results/fe-bcc-context-001",
    review_reason="Inspect interphase datasets and shared GAS reference effects",
    trusted_inputs=True, acknowledge_nonconverged=True,
    preview_only=True,  # No shared-effect acknowledgment or implementation approval.
    context_datasets_directory="/path/to/ESPEI-datasets/datasets/1-unary/Fe",
    context_configuration=context,
)
```

`preview_only=True` requires `acknowledge_shared_symbols=False` (the default). It
writes explicitly named `preview.xml` / `registry-preview.json` rather than the
normal root implementation outputs, and records `mode="hypothetical_preview"`.
The isolated generation artifacts remain in `generation/`. Inspect this preview
**before** deciding whether to acknowledge shared effects or implement anything.
Default non-preview operation retains its acknowledgment gate; context does not
silently bypass that gate or grant scientific acceptance.

Comparison selectors match exact `dataset_phases`, `dataset_components`, and
`dataset_output` sequences/labels. They do not parse an arrow/sign from names or
comments. Each comparison supplies one property (`CPM`, `GM`, `HM`, or `SM`) and
an explicit linear combination of endpoint terms. Terms use dataset temperature
and pressure unless a fixed positive `temperature` is supplied. For example:

- Reverse differences need a separately declared selector and reversed coefficients.
- `DG` tables can map explicitly to a `GM` difference, and `DS` tables to `SM`.
- Same-phase DH increments can declare two HM terms for the same endpoint: `+1`
  at dataset T and `-1` at `temperature=298.15`. Do not confuse this with interphase DH.
- `solver_endmember` declares which endpoint the dataset's **single supplied solver**
  describes. Legacy two-phase Fe files often supply only BCC's `[1,3]` solver;
  FCC's `[1,1]` mapping must still be supplied independently. Never reuse BCC's
  site ratios/configuration for the second phase.

Every comparison requires a `reference_convention`; configuration and term fields
are checked strictly to catch misspelled references. Ambiguous/missing mappings,
unmapped formation outputs, unsupported table kinds, and unconfigured affected
endmembers stay explicit `not_checked` evidence, not passes. Disabled tables are
inventoried but not evaluated. T=0 rows remain unavailable without a cutoff; missing
phases, incompatible endpoints, unsupported ordered coupling/models, missing mass
metadata, and nonfinite predictions also produce explicit unavailable evidence.
Malformed **mapped** observation payloads fail instead of silently disappearing.

The HTML includes the in-scope dataset inventory, per-source before/after RMSE and
coverage, experimental/property/residual/change plots, and Cp/G/H/S effect plots
for mapped selected/affected/comparator endpoints. Affected endpoint effects are
sampled on the staged grid even without experimental data. Missing maps and
partial coverage remain visible. All images are embedded and also retained/hash-
recorded as PNGs. No errors are pooled across sources/properties, no uncertainty
or acceptance threshold is inferred, and these comparisons are not automatically
independent validation of the fit.
The staged grid probes the selected fit's branches; it does not automatically
establish complete boundary/temperature coverage for every comparator phase.

`context-review.json` stores aligned observations, predictions, changes, statuses,
full comparison definitions, and consumer coverage. Relevant raw dataset snapshots
go under `inputs/context-datasets/`; relative source hashes for the entire supplied
inventory are retained. All source bytes are rechecked before bundle completion,
including newly added/removed tables. Completed bundles are never rewritten.

The loader `load_endmember_review_data` and evaluator
`evaluate_endmember_review_context` can also be called directly on supplied
databases, independently of file generation. They do not load plugins or fit data.
Named endpoints support compounds and multiple endmembers in the same phase; full
phase Models are evaluated at explicit one-hot site fractions. Shared-consumer
coverage matches the **exact ordered constituent array**, not just the phase name.
Sampling an endpoint does not validate a mixing record or all alloy/interphase
behavior; unsupported consumer configurations remain not checked.

## Output and interpretation

- `database.xml` and `LCRefstates.json`: the coordinated full review outputs.
  Hypothetical preview mode instead names these `preview.xml` / `registry-preview.json`.
- `inputs/`: full input snapshots, selected-stage evidence, source definitions,
  candidate/trial/offset/Cp evidence, source manifest, and generated isolation seed.
- `generation/`: copied plugin/registry/unchanged SER, generated models/database,
  specification, log, and fresh binding/XML evaluation evidence.
- `plan.json`, `symbol-impact.json`, `evaluation.json`, `Cp-comparison.json`, and
  `implementation.json`: exact scope, consumer inventory, predictions, preserved
  source limitations, per-property discrepancies, all-record XML checks, and hashes.
- `report.html`: escaped dynamic text, inline styles, no JavaScript/remote assets,
  all target and optional context PNGs embedded. Standalone plots are retained as well.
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

For carrying a staged proposal forward against an evolving full database, see
[read-only integration planning](endmember-integration.md). The initial change-set
contract detects scoped conflicts and stale structural review contexts. Separate
authorized scoped application reuses unchanged review evidence and preserves
unrelated destination edits, without refitting, repeating scientific review, or
installing live outputs.
