# Unary thermochemical export trials

This is a **disposable review workflow**, not live promotion. A reviewed Cp
candidate can be exported through the companion LCRefState plugin into a trial
database, compared with energy/entropy measurements, and given a separately fitted
affine correction. The Cp candidate and all source inputs remain unchanged.

Follow the [candidate retention policy](candidate-fitting.md#candidate-artifact-retention):
keep the latest three complete Gibbs candidate folders per target during fitting,
separately from the three Cp folders. Baseline/corrected stages within one trial
count as one candidate. Pin any older Cp/trial folder still required by a retained
result. Only the user's explicit promotion decision reduces the active history
to the selected compatible Cp/Gibbs pair; completing a trial does not trigger
cleanup, acceptance, or installation. The trial runner does not prune folders.

## Combined pre-calibration review

For elemental and compound candidates, use **one disposable baseline and one
review report** to check export fidelity and experimental agreement before
fitting any H/S offsets. Keep the Cp candidate and its named coefficients
unchanged. An observation-free export check alone is not the normal
pre-calibration review.

1. **Export fidelity:** compare fitted Cp with the generated pycalphad Cp on the
   same grid before and after XML round-trip. Include the positive experimental
   Cp temperatures and exact and one-sided probes at magnetic, melting, and
   other model boundaries. Report fitted-versus-exported differences separately
   from XML round-trip differences.
2. **Experimental agreement:** show the saved fitted and exported Cp against
   the candidate's experimental Cp rows, with residuals on the same declared
   basis. Draw fitted, baseline, and exported predictions as lines and experimental
   observations as unconnected points in every comparison figure. Label synthetic
   targets separately and retain unavailable predictions (for example, native
   evaluation at 0 K) as unavailable. Where thermochemical
   observations have a declared comparison basis and reference mapping, compare
   them against the same uncorrected baseline. Inventory sources with unresolved
   mappings rather than comparing them as raw G/H/S or using them as anchors.
3. **Review before calibration:** distinguish transfer or serialization issues
   from experimental model discrepancies and reference mismatches. Only then
   select the H/S anchors, reference convention, scales, and weights for a
   separately authorized calibration. Neither a completed report nor close
   export agreement establishes scientific acceptance.

This guidance does not expand which targets the current tools support or add a
new CLI mode. The existing stable-unary
`FE-review-bcc.py` command below attempts calibration in the same invocation;
it does not pause for pre-calibration review. Do not use it as a review-only
command. The separately scoped [nonstable unary baseline producer](nonstable-unary-baselines.md)
remains observation-free.

After calibration, use the [combined all-phase energy review](endmember-implementation.md#combined-all-phase-energy-review)
to report shared-reference effects, single-phase experimental comparisons, and
interphase comparisons together. Keep that check separate from fitting offsets.

## Fixed two-state energy baseline (in memory)

The first two-state energy-fitting layer is available independently of the trial
runner. It **does not enable FCC/nonstable export or offset fitting**. Given an
in-memory `CandidateFit` and its original model definitions:

```python
from libreCalphad.fitting import (
    prepare_fixed_energy_models, evaluate_twostate_baseline,
)

prepared = prepare_fixed_energy_models(
    candidate, original_models, reset_offsets=True,
)
two_state = prepared["models"]["two-state"]
review = evaluate_twostate_baseline(
    [300.0, 800.0, 1500.0],
    expression=two_state["expression"],
    coefficients=candidate.coefficients["two-state"],
    normalization_basis=prepared["normalization_basis"],
)
```

`prepare_fixed_energy_models` requires exact agreement with the candidate's
original `model_configuration` and exact named coefficient coverage. All returned
coefficient instructions are `[saved_value, "fix"]`; optimizer indices, cached
`symbols`/`variable_values`, and unrelated metadata are not active coefficients.
Expression objects and numeric temperature bounds are copied without changing
their conventions. Preparation recognizes the Cp adapter's model families, but
does **not** establish their energy-evaluation or export support. Unknown families
are rejected, never dropped. No phase, reference mapping, or compound normalization
is inferred.

The required boolean `reset_offsets` makes resetting explicit. With `True`, present
`offset.HM`/`enthalpy`, `offset.SM`/`entropy`, `HM_increment`, `SM_increment`, and
`melt.solid_enthalpy`/`solid_entropy` become zero; `offset_resets` records their
previous and new values. Duplicate aliases and malformed increment values are
rejected. Missing optional terms are not inserted. With `False`, their saved values
are retained. Neither choice changes the saved named Cp coefficients. Zero melt
constants are placeholders for later continuity recalculation, not a completed
total-energy baseline. The returned models are configuration objects: infinite
temperature bounds remain numeric, not strict-JSON evidence tags.

Numerically invalid candidates are rejected. A valid but non-converged candidate
requires `acknowledge_nonconverged=True`; its outcome is preserved. An all-fixed
candidate remains `not_optimized`. This acknowledgment covers preparation only,
not later trial, implementation, or promotion gates. The caller remains responsible
for candidate bundle/hash verification before supplying the in-memory object.

`evaluate_twostate_baseline` accepts a trusted Gibbs-difference expression and named
scalar coefficients. It binds actual expression symbols through the shared
two-state helper, then differentiates
`G = -R*T*log(1 + exp(-delta_G/(R*T)))` to obtain HM, SM, and CPM. In particular,
temperature-dependent gaps retain their first/second-derivative contributions.
It returns finite strict-JSON evidence with aligned `temperature` and `properties`
(`GM`, `HM`, `SM`, `CPM`), named coefficients, units, the declared basis, gas
constant, and an explicit **two-state contribution only** scope. It is not the
whole phase Gibbs energy or an independently established H/S reference.

Only nonempty one-dimensional positive finite temperature sequences are accepted.
Pressure dependence, missing/malformed required coefficients, and undefined or
nonfinite predictions fail explicitly. No masks, native GD window, melting policy,
site-ratio conversion, T=0 limit, or extrapolation validity is inferred. Cp comes
from Gibbs derivatives, not the legacy sanitized Cp evaluator. The existing energy
formula is unchanged: finite evaluations can still lose precision (for example,
`log(1+exp(...))` at low temperature); this is not the deferred numerical-stability
fix. The legacy Cp `nan_to_num` behavior also remains unchanged.

Neither function fits, reads/writes files, discovers plugins, or changes inputs.
Imports are lightweight; scientific dependencies load only on invocation. The
separately invoked [nonstable unary baseline producer](nonstable-unary-baselines.md)
now handles disposable LCRefState/native generation, including two-state GD,
without fitting offsets. Native/export parity, melting continuity, and
observation/offset calibration remain separate subsequent steps. The current
stable-unary offset trial runner still rejects two-state models.

## BCC Fe command

From the repository root, using trusted local inputs:

```sh
python3 libreCalphad/databases/LC-steels_validation/FE/FE-review-bcc.py \
  --candidate-directory libreCalphad/databases/LC-steels_validation/FE/fe-bcc-001 \
  --models-file libreCalphad/databases/LC-steels_validation/FE/FE-params.json \
  --datasets-directory /path/to/ESPEI-datasets/datasets/1-unary/Fe/non-equilibrium-thermochemical \
  --registry-file /path/to/librecalphad-refstates/LCRefstates.json \
  --ser-file /path/to/librecalphad-refstates/LCSERparams.json \
  --plugin-source /path/to/librecalphad-refstates/refstate.py \
  --seed-database libreCalphad/databases/LC-steels-thermo.xml \
  --output-dir libreCalphad/databases/LC-steels_validation/FE/fe-bcc-thermo-001 \
  --energy-scale 1000 --entropy-scale 1 \
  --increment-reference-temperature 298.15 \
  --reference-convention 'GM/HM use a fixed enthalpy zero; SM is absolute; declared, not independently verified' \
  --normalization-basis 'Supplied per-mole-of-atoms basis; no conversion applied' \
  --review-reason 'Review the selected Cp candidate using energy and entropy data' \
  --acknowledge-nonconverged --trusted-inputs
```

All file/dataset paths are explicit; relative paths use the working directory.
The output directory must be new with an existing parent, and must not be within
the candidate bundle or dataset tree. Partial failures are retained with an
`.incomplete` marker. A complete bundle requires `manifest.json` and no marker.
The completion manifest hashes every artifact; completion is not scientific approval.
Use the appropriate database validation folder for Gibbs-energy candidates and
follow the shared [candidate retention policy](candidate-fitting.md#candidate-artifact-retention).

`--trusted-inputs` acknowledges execution of the selected plugin source and symbolic
model parsing. These are **not a sandbox or a safe interface for untrusted inputs**.
Neither import nor `--help` starts scientific engines or reads inputs. Exit 0 means
a completed trial with rank-two offsets, 1 means a completed underdetermined trial
with no corrected database, and 2 means an input/operational error. Non-converged
Cp candidates require explicit acknowledgment and a review reason; their status
is preserved, not relabeled as convergence or acceptance. Invalid candidates are
refused. Model definitions must match the original candidate inputs, and candidate
completion markers/file hashes are verified before generation.

The hash-verified `candidate.json` must explicitly declare its `phase` and
ordered `constituent_array` in `provenance.caller.target` (direct fit) or
`provenance.selection_record.target` (benchmark selection). If both are present,
both must match the requested target; any declared `site_ratios` must also
match. The runner does not infer a target from datasets, benchmark prose, or an
external receipt. The stable-unary implementation reader applies the same checks
to the candidate snapshot saved in the trial.

## Generation and isolation

1. Reconstruct export models from **named candidate coefficients** and matching
   caller-selected definitions. Remove optimizer indices, cached `variable_values`,
   and fit instructions. Keep the complete candidate snapshot separately.
2. Copy the supplied LCRefState plugin source, registry, and SER file into the
   trial. The registry maps the stable model to the bare element and the stable
   phase to its `GHSER` alias; unrelated entries remain intact. SER bytes are copied
   unchanged. A disposable entry-point metadata directory makes this copied plugin
   discoverable without installing anything or changing the companion checkout.
3. Start a fresh worker, scope reference-state entry-point discovery to the
   explicitly staged plugin (not unrelated installed plugins), and verify its path
   and all three ESPEI
   dictionary bindings, and export native parameters with
   `upsert_db_param_from_models`. Require compatible existing phase hints; never
   change a phase-wide magnetic hint to accommodate a fit. Refuse undeclared native
   contributions and duplicate/nonzero-order native records rather than silently
   deleting or summing them.
4. In the disposable seed only, remove the selected target's unary `G` records and
   stable `GHSER` symbol so ESPEI does not preserve stale references. ESPEI assigns
   the unary `G` through LCRefState; there is no alternate direct Gibbs writer.
   Record the replacement scope. Phase definitions, hints, SER, and unrelated
   parameter records are preserved. Existing symbols shared by other phases can
   change their effective energies; those phases are **not validated by this trial**.
5. Use an empty ESPEI dataset collection: this step assigns references, not a
   second fit of Cp, mixing, or thermochemical polynomials. Evaluate the generated
   database before XML serialization and after reloading the saved XML.
6. Calibrate offsets against baseline **generated-database** predictions, stage a
   corrected registry, and repeat fresh-process generation/evaluation. Verify the
   observed H/S/G shifts, Cp invariance, and XML round-trip differences descriptively.

The offset-calibrating runner supports stable unary targets with one non-vacancy atom
per formula and strictly unary phases/seeds. The FE wrapper declares FE:VA, site
ratios `[1,3]`, fixed BCC `p=0.37`, atmospheric pressure, a 1–2301 K grid at 5 K
spacing, 298.15 K, and exact/one-sided probes at initial and returned magnetic/melt
boundaries and finite symbolic boundaries. The reusable runner requires an explicit
target, grid, and pressure; it does not infer Fe conventions. This is not a compound,
alloy, multi-phase offset, or arbitrary native-model exporter. Supported models are
Einstein, Xiong, melt, affine offsets, and symbolic Cp terms. Other models (including
Debye and two-state) are explicitly rejected, never silently dropped. The separate
[nonstable baseline-only producer](nonstable-unary-baselines.md) supports native GD
without opening this calibration gate.
Symbolic export requires explicit ordered numeric temperature bounds; signed
infinite endpoints are preserved as numeric input bounds, never decoded from
strict-JSON evidence tags or replaced with arbitrary cutoffs.

## Observation and correction definitions

The narrow reader selects active exact phase/component matches for CPM, GM, HM,
SM, DH, and DS. Require one manual endmember configuration, exactly matching site
ratios, one positive pressure, finite nonnegative T, a reference, and values of
shape `(1, number_of_T, 1)`. Scalar T is supported. Selected malformed records fail.
Disabled records are skipped before payload validation; outside-target and
unsupported outputs are inventoried, not represented as passes. Original dataset
filenames/hashes and aligned observations are saved. No unit/site-ratio/reference
conversion is inferred from filenames, comments, or property labels.

At this boundary **DH/DS mean same-phase increments from an explicitly supplied
reference temperature**. Verify that the original table actually uses that
reference before supplying it. A quantity measured for one phase but referenced
to a different phase at a fixed temperature needs an explicit mapping outside
this reader (for example, [Orr and Chipman's FCC Fe entropy table](../libreCalphad/databases/LC-steels_validation/FE/README.md#bcc-thermochemical-exportreview-trial)).
Outputs such as `DH-BCC_A2-FCC_A1` are same-temperature interphase differences
and are not used by this first unary calibration. Formation properties
also need separate declared reference mappings and are not reinterpreted here.
T=0 observations remain present with unavailable predictions; the evaluator does
not evaluate singular native expressions at zero or replace zero with a cutoff.
pycalphad values use its per-mole-of-atoms basis. Compatibility with the supplied
measurement basis is explicitly declared, not established automatically.

### TODO: Add units and conversions for ESPEI-datasets

- Add explicit source units and molar basis to ESPEI-datasets thermochemical
  records and document how to annotate legacy records without changing their
  numerical values or reference conventions.
- Define and test a supported conversion table for common and historical units
  (for example, kJ/mol and documented calorie-based units). Convert compatible
  values to the units expected by pycalphad: J/mol of atoms for G and H, and
  J/(mol of atoms K) for S and Cp. Require an explicit calorie definition when
  it matters, and an explicit amount basis and molar mass for mass-based data.
- Keep units, amount basis, and thermochemical references separate. Validate
  dimensional compatibility and record source units, applied conversion, and
  resulting basis in provenance. Do not guess missing or ambiguous units or
  count vacancies as atoms.

Current readers still use values as supplied; this TODO does not enable
conversion or change existing datasets or candidates.

### Affine correction

Only two extra constants are fitted:

```text
delta_G(T) = delta_H - T*delta_S
H_corrected(T) = H_baseline(T) + delta_H
S_corrected(T) = S_baseline(T) + delta_S
Cp_corrected(T) = Cp_baseline(T)
```

Use all supported energy/entropy observations simultaneously. HM, SM, and GM
sensitivities to `(delta_H, delta_S)` are respectively `(1,0)`, `(0,1)`, and `(1,-T)`.
DH/DS sensitivities are exactly `(0,0)` because the offsets cancel. Their errors
remain in the reported joint objective and diagnostics, but are excluded from the
linear solve: they cannot create identifiability or be improved by constants.
GM constrains enthalpy offsets only under a genuinely fixed enthalpy-zero
convention; if it is actually `G-H(298)`, it requires a different mapping. Renaming
an output is not evidence of that convention.

The objective is `sum(weight * (residual / scale)**2)`. The CLI uses equal point
weights, one declared energy scale for GM/HM/DH and one entropy scale for SM/DS.
The example's 1000 J/mol and 1 J/(mol K) scales are exploratory choices, **not
experimental uncertainties or an acceptance policy**. The Python API
`libreCalphad.fitting.offsets.fit_thermochemical_offsets` accepts explicit positive
row weights and per-property scales. It takes supplied aligned predictions and
does not evaluate models or write files. Rank is checked after column equilibration;
underdetermined problems produce no applicable minimum-norm correction. No
covariance, confidence intervals, or experimental independence are inferred.
Tabulated GM/HM/SM from the same reference may be correlated; overlapping sources
and temperature sampling affect the chosen least-squares compromise.

## Review bundle

- `candidate.json`, input-file snapshots/hashes, and dataset selection inventory.
- `observations.json` and `offset-fit.json`: aligned observations, sensitivities,
  residuals, weights/scales, rank, per-output and per-source summaries.
- `baseline/` and, if determined, `corrected/`: models, plugin copies with registry
  and unchanged SER, native-updated seed, generated `database.xml`, generation log,
  pre/post XML predictions, and generator/reference-binding evidence.
- `Cp-comparison.json`: fitted-versus-exported Cp on the explicit grid. This is
  separate from the experimental residuals; good agreement with experiments does
  not prove a faithful export.
- `plots/`: CPM/GM/HM/SM/DH/DS comparisons, residuals, parity, and a separate Cp
  export-discrepancy plot. Missing observation categories have explicit placeholders.
- `trial.json`, `report.html`, and `manifest.json`: review summary, transfer/round-trip
  differences, retained seed and plugin SER metadata, limitations, software versions,
  and hashes of inputs, relevant implementation sources, and generated artifacts.

`report.html` is self-contained: all seven PNG plots are embedded as base64 data
URLs, and styles are inline. Open it directly in a browser or copy the HTML file
alone for offline review; it needs no server, JavaScript, remote assets, or sibling
plot files. Standalone PNGs remain in `plots/` and are hashed alongside the HTML
in the completion manifest. Dynamic report text is HTML-escaped. Trial reports no
longer generate `report.md`; input Cp candidate reports and existing completed
trial bundles remain unchanged. Newly saved Cp candidates include both Markdown
and standalone HTML reports; see the
[candidate-fit guide](candidate-fitting.md#save-a-candidate-review-bundle).

Absolute error metrics are not pooled across different outputs/units. Joint
least-squares contributions are dimensionless after the declared residual scaling;
affine-transfer and XML round-trip errors are reported separately by output.

Review the **remaining shape errors** in DH/DS and Cp independently of affine
improvements in GM/SM. No higher-order temperature correction is fitted: it would
change Cp and require a separately authorized fitting decision. Existing magnetic
formula, gas-constant, boundary, and normalization discrepancies are not repaired
or accepted by this step. SER convention agreement, independently established H/S
references, interphase behavior, and assessment acceptance remain `not_checked`.
No live file promotion command is provided yet.

After trial review, the separate [endmember implementation layer](endmember-implementation.md)
can regenerate a selected unary stage and transfer its explicit records/registry
entries into a copy of a full multicomponent database. It preserves live inputs,
inventories shared-symbol consumers, and creates a separate HTML review bundle;
trial completion does not invoke it or authorize promotion.
That report can also include explicitly mapped interphase/experimental context
and shared-reference consumers (for example, GAS linked through `GHSERFE`). Its
hypothetical preview mode allows reviewing these effects before acknowledging a
shared-reference implementation. These additional datasets do not refit Cp or
the unary affine offsets, and existing completed trial bundles remain unchanged.
