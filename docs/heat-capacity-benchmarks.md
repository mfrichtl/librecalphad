# Controlled heat-capacity solver benchmarks

`libreCalphad.fitting.benchmark_heat_capacity_fits` compares fitting routines on
**caller-selected data and models**, without choosing a model, solver default,
scientific winner, or accepted assessment. It performs no I/O, export, plugin
discovery, or live assessment update. See the [candidate-fit guide](candidate-fitting.md)
for the objective, supported models, explicit scaling, and solver limitations.

## Small paired comparison

```python
from copy import deepcopy
from libreCalphad.fitting import benchmark_heat_capacity_fits

datasets = [{
    "output": "CPM", "conditions": {"T": [0.0, 300.0, 600.0]},
    "values": [[[0.0], [3.0], [6.0]]], "reference": "synthetic example",
}]
first = {"symbolic": {
    "expression": "a*T", "a": [0.005, [0.0, 0.05], "fit"],
}}
second = deepcopy(first)
second["symbolic"]["a"][0] = 0.015

comparison = benchmark_heat_capacity_fits(
    datasets,
    {"first": first, "second": second},
    parameter_scales={"symbolic": {"a": 0.01}},
    normalization_basis="Synthetic supplied Cp basis; no conversion",
    repeats=2,
    provenance={"purpose": "isolated numerical example"},
)
assert len(comparison["runs"]) == 12
assert comparison["assessment_status"] == "unapproved"
```

The fixed comparison arms are:

| Arm | Routine | Coordinates |
|---|---|---|
| `nelder_mead_unscaled` | Existing Nelder–Mead | Physical coefficients |
| `nelder_mead_scaled` | Existing Nelder–Mead | Caller-declared named scales |
| `trf_scaled` | Bounded trust-region least squares, linear loss | Same named scales |

This separates scaling effects from solver effects. Both backends retain their
existing settings/budgets; this is **not an equal-call or equal-runtime experiment**.
Actual fitting model calls include finite-difference probes. Reported backend
evaluation counts retain their backend-specific meanings.
Stopping tests are not matched in physical coefficient units: scaling changes
coordinate-based step tolerances, and TRF also uses gradient/cost stopping tests.
Treat objective/work/runtime comparisons as descriptive, not proof of equal
accuracy at an equal computational budget.

## Inputs and comparability guards

`benchmark_heat_capacity_fits(datasets, starts, *, parameter_scales,
normalization_basis, repeats=2, provenance=None, on_result=None)` returns a
strict-JSON-compatible dictionary. Inputs are detached. Scientific imports are
deferred until invocation, without ESPEI/reference-plugin discovery.

- Dataset selection, property meaning, units, molar basis, and model adequacy belong
  to the caller. No normalization, uncertainty weights, source balancing, outlier
  removal, or composition-dependent solver is inferred. Do not pool alloy
  occupancies into a temperature-only curve or treat formation Cp as absolute Cp.
- `starts` is a nonempty ordered mapping of labels to trusted model dictionaries.
  All starts are checked **before any fit**. Only effective fitted initial values
  may differ. Definitions, fixed values, flags, effective physical bounds, prepared
  temperatures/Cp/reference labels, and synthetic masks must match exactly.
- Each start requires at least one effective fitted coefficient and a complete
  named `parameter_scales` mapping. The same scales apply to both scaled arms;
  the baseline remains unscaled. Scales are not selected from phase names.
- Changing a fitted initial melting temperature can change the retained observations
  or synthetic targets. Such starts are rejected, rather than compared as if they
  had the same objective. The duplicated synthetic final point remains unchanged.
- Returned candidate rows, original model configuration, basis, and objective
  definition are checked again. Drift aborts comparison, not merely one solver run.
- `repeats` is a positive integer. With two or more valid returned candidates per
  start/arm, exact repeatability compares coefficients, objective, predictions,
  outcomes, optimizer diagnostics/counts, and backend evidence. One repeat, errors,
  or numerical invalidity leave repeatability unavailable, not a pass.

Keep experimental references distinguishable. To review **per-file** residuals
when several files share a citation, callers can label DataFrame `reference` rows
with relative source names and retain original citations in another column/raw
source snapshots. This changes labels only, not values or numerical weights.

## Timing, errors, and returned evidence

Execution is serial in declared start order. Arm order rotates by start/repeat to
reduce a fixed first-arm bias; the actual sequence is recorded. There is no random
multistart search, process isolation, warmup optimization, CPU-time accounting,
confidence interval, or statistical timing claim.

`elapsed_seconds` covers the candidate adapter, including its preparation,
configuration snapshots, optimizer, and named-coefficient prediction review. It
excludes scientific imports, report assembly, diagnostics generation, and callback
I/O. Timings are machine/environment dependent; compare them alongside objectives,
model calls, termination, bound flags, and per-source/temperature residuals.

Each run retains a full candidate snapshot and `build_fit_diagnostics` output,
or a known fit/configuration exception's type/message. Error-run objectives and
model-call counts remain unavailable: **an exception is not a zero-cost fit**.
There are no automatic retries or fallback solvers. Unexpected exceptions propagate.

The result also contains software versions, original starts/named initial values,
declared scales/basis/caller provenance, effective physical bounds, exact objective
rows, an objective-row SHA-256, execution order, and descriptive per-start/arm
summaries. The row fingerprint is **not verification of external source files**.
Caller provenance cannot override generated evidence.

`on_result` optionally receives a detached run snapshot after each attempt,
outside the timed region. Use it to checkpoint evidence from long runs. Mutation
cannot change the retained report; callback errors propagate immediately rather
than claiming later runs completed. The helper does not create directories or
save anything automatically.

## Reviewing real data

Start with a few contrasting cases: a nearly constant liquid curve, a narrow
low-temperature lattice dataset, and a magnetic/branch-sensitive model. Declare
the model and physical starts **before** examining solver outcomes. Compare the
same observations, bounds, fixed coefficients, masks, objective, and physical
starts across arms. Review sensitivity across starts as well as repeatability.
For a new model template, check its predictions against an independent expectation
from the named coefficients first: shared evaluation and finite/converged results
do not establish correct symbolic coefficient binding. Preserve an unusable pilot
as evidence; use a separately verified declaration in a new experiment rather than
silently repairing the fitter, rewriting the pilot, or rerunning unaffected cases.
The shared Cp fitter now binds symbolic coefficients by name (see the
[binding contract](candidate-fitting.md#symbolic-cp-coefficient-binding)), but this
correction does not repair or validate earlier saved results. Keep code revisions
explicit; do not pool pre-/post-correction runs as if they evaluated the same model.
Add gas and a separately reviewed compound case before claiming broader coverage.
Ambiguous property labels or normalization need preflight review, not optimizer
escalation; composition-aware alloy fitting remains a separate requirement.

For a saved experiment, use a new directory outside source inputs, preserve raw
selected sources and model definitions, record relative names/hashes, code versions
and environment/thread settings, and recheck source bytes afterward. Keep failed
attempts and partial evidence; write a completion manifest last and never overwrite
a completed experiment. Generated results are not committed unless requested.

Scientific review reports should be standalone HTML with escaped dynamic text and
inline plots from **supplied saved rows**, not new model evaluations. Separate
experimental and synthetic scopes, show missing/error evidence explicitly, and
retain raw JSON/standalone plots with hashes. Report interphase/shared-reference,
Cp-export parity, reference/SER, and acceptance checks as **not checked** here.
This is an optional experiment review, not a new mandatory export/promotion report.

Lower in-sample objectives, local convergence, and repeatable numbers do not imply
physical validity, model identifiability, thermodynamic parity, uncertainty, or
scientific acceptance. No benchmark automatically changes a default or promotes
a fit into a registry/database.
