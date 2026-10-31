# Candidate-fit result contract

`libreCalphad.fitting` defines an **unapproved candidate**, separate from numerical
fitting, assessment acceptance, and export. The contract types provide in-memory
results and detached dictionary snapshots. The separate `fit_heat_capacity_candidate`
adapter calls the existing numerical fitter on caller-selected data. Neither API
writes files, updates registries/databases, or changes the existing FE scripts.
Importing `libreCalphad.fitting` loads no scientific engines or plugins; invoking
the fitting adapter loads its scientific dependencies but not ESPEI/reference plugins.

## Types

- `FitObjective(name, definition, units)` describes the actual objective. State
  weighting, zero handling, and synthetic targets in the definition; no universal
  objective scale or acceptance threshold is inferred.
- `OptimizerDiagnostics(performed, success, status, message, method,
  iterations=None, evaluations=None)` preserves optimizer-reported facts. Counts
  may be unknown. `success` determines convergence; status codes are not interpreted.
  For all-fixed evaluations, set `performed=False`, `success/status/method=None`,
  and iterations to zero or unknown. Evaluations may include the fixed evaluation.
- `CandidateFit(coefficients, objective, objective_value, optimizer, predictions,
  provenance)` holds named model coefficients, diagnostics, and supplied evaluation
  evidence. All fields are required; there is no implicit successful result.

`coefficients` maps model names to **named numeric coefficients, fitted and fixed**,
for example `{"einstein": {"theta": 300.0}, "xiong": {"p": 0.37}}`. This is **not**
the legacy fitter's model dictionary with instruction lists, bounds, vector indices,
or `variable_values` caches. Do not pass it directly to current exporters. A model
may have no coefficients (e.g. a constant expression), but the model mapping must
be nonempty. Conversion from the existing fitter is handled by the adapter below;
the contract itself does not discover coefficient names, physics, or FE conventions.

`predictions` contains a caller-supplied flattened list or tuple evaluated for this
candidate. Declare the evaluation conditions, point ordering, normalization, and
experimental versus synthetic scope in `provenance`. Keep model definitions and
input configuration there too, alongside selected data identifiers, revisions, or
software versions. Provenance must be supplied explicitly but its completeness
is not validated; an empty mapping is not a claim of reproducibility. Do not include
credentials or sensitive absolute paths.

## Outcome rules

| Supplied numerical evidence | Optimizer | Outcome |
|---|---|---|
| Any nonfinite coefficient, objective, or prediction; or empty predictions | Any | `invalid` |
| Finite coefficients/objective and nonempty finite predictions | Not performed | `not_optimized` |
| Same | Performed, success false | `not_converged` |
| Same | Performed, success true | `converged` |

`numerically_valid` covers **only those finite-value checks**. `numerical_issues`
records every detected issue. An invalid candidate retains the original optimizer
diagnostics, including a reported success, rather than rewriting them. A valid but
unsuccessful optimization likewise retains its candidate coefficients for review.
Malformed contracts (wrong types, contradictory all-fixed diagnostics, etc.) raise
specific `TypeError`/`ValueError` exceptions; they are not numerical fit failures.

No physical parameter bounds, model coverage, data adequacy, thermodynamic parity,
coefficient/prediction/objective consistency, or fit acceptance is checked. Even an
extremely poor finite objective can accompany `converged`. No outcome authorizes
export or promotion, and no approval field or automatic eligibility flag is provided.

## Example (supplied synthetic result; no fitting)

```python
from libreCalphad.fitting import CandidateFit, FitObjective, OptimizerDiagnostics

candidate = CandidateFit(
    coefficients={"einstein": {"theta": 300.0}},
    objective=FitObjective(
        name="relative_residual_norm",
        definition="L2 norm of relative residuals; equal weights; no synthetic points",
        units="dimensionless",
    ),
    objective_value=0.1,
    optimizer=OptimizerDiagnostics(
        performed=True, success=False, status=2, message="Iteration limit.",
        method="Nelder-Mead", iterations=200, evaluations=400,
    ),
    predictions=[20.0, 24.0],
    provenance={
        "dataset_ids": ["synthetic-cpm"],
        "conditions": {"T": [300.0, 600.0], "P": 101325},
        "model_configuration": {"einstein": {"theta": [250, "fit"]}},
        "normalization_basis": "J/mol/K on the declared measurement basis",
    },
)
assert candidate.outcome == "not_converged"
assert candidate.numerically_valid
```

## Snapshots and numerical values

Candidate inputs are detached and recursively read-only. `to_dict()` returns a
fresh mutable snapshot with `schema_version: "1.0"`, coefficients, objective
(including value), optimizer diagnostics, predictions, provenance, outcome,
numerical validity, and issues. It performs no persistence or promotion.

Coefficients, objective, and predictions accept Python `int`/`float`, not booleans;
scientific arrays/scalars must be explicitly converted (as the adapter below does).
Nonfinite numerical results remain numeric in the candidate for inspection, but
snapshots encode them as `{"kind": "nonfinite", "value": "NaN"}` (or `"Infinity"`/
`"-Infinity"`). Thus even unsuccessful/invalid candidates support
`json.dumps(candidate.to_dict(), allow_nan=False)` without losing the failure.

Provenance accepts finite JSON-compatible metadata (also tuples/mappings, frozen
on construction). Scientific objects, cycles, non-string keys, and raw nonfinite
metadata are rejected. Explicitly encode infinite configuration bounds using the
same tags; these are evidence, not decoded executable model inputs. Infinite bounds
are not infinite coefficients. Raw fitting inputs remain unchanged.

## Fit-only heat-capacity adapter

```python
from libreCalphad.fitting import fit_heat_capacity_candidate

# Selected synthetic CPM data, not a live assessment or a file-loading instruction.
datasets = [{
    "output": "CPM", "conditions": {"T": [300.0, 600.0]},
    "values": [20.0, 24.0], "reference": "synthetic",
}]
candidate = fit_heat_capacity_candidate(
    datasets,
    {"einstein": {"theta": [300, "fix"]}},
    normalization_basis="J/mol/K on the supplied measurement basis",
    provenance={"dataset_ids": ["synthetic-cpm"]},
)
assert candidate.outcome == "not_optimized"
```

`fit_heat_capacity_candidate(datasets, models, *, normalization_basis,
provenance=None)` returns a `CandidateFit`, without persistence, plotting, export,
or acceptance. Select active CPM datasets **before** calling it; it does not load
ESPEI datasets, apply disabled flags, or discover elements/phases. Supply the same
list/tuple of ESPEI-format CPM dictionaries or DataFrame (`temperature`, `Cp`,
optionally `reference`) accepted by the legacy fitter, together with its model
configuration. Inputs are copied; they are not updated with fitted values.

`normalization_basis` is a required nonempty declaration, **not** a unit conversion
or a verification of site-ratio/measurement normalization. Models use the legacy
fitter's units. Only scalar numeric named coefficients are adapted; symbolic model
definitions are retained as expression text, not evaluated as coefficient values.
Expression-valued offsets and other nonnumeric coefficients are rejected explicitly.
Expressions must be trusted inputs, as in the existing symbolic fitter.

### Numerical behavior preserved

- The adapter calls `models.heat_capacity.fit_heat_capacity` with `verbose=False`.
  It preserves Nelder-Mead, `adaptive=False`, `maxiter=200 * number_of_variables`,
  legacy parameter bounds, model formulas, gas constant, and residual definition.
- Both paths share internal objective-data preparation and combined-Cp evaluation
  helpers. Predictions are evaluated using returned **named coefficient values**,
  not reconstructed from optimizer-vector indices or `variable_values` caches.
  This is numerical reuse, not independent thermodynamic validation.
- Predictions correspond to the **exact objective rows**, including legacy
  synthetic melt targets, rather than a separate validation grid. Rows are sorted
  by temperature before preprocessing. Melt preprocessing uses the **initial**
  `T_melt` cutoff, even when that parameter is later optimized. The eleven appended
  targets include the duplicated final point. These choices are recorded, not fixed
  by this step; they should be reviewed separately before changing the objective.
- The supplied `liquid_Cp` still causes the backend to fix the melt constant to
  `liquid_Cp - 3*R` when a lattice model is present (otherwise `liquid_Cp`). The
  initial and returned configurations both remain available for inspection.
- Legacy symbolic parameter ordering and helper-level numerical sanitization
  (such as `nan_to_num` in some model functions) are unchanged. Finite predictions
  do not prove that intermediate calculations were finite or physically correct.
- A backend non-convergence result is returned, not discarded. A nonfinite reported
  objective or coefficient makes the candidate invalid. When any coefficient is
  nonfinite, prediction evaluation is skipped, the prediction sequence is empty,
  and that decision is explicit in provenance. Nonfinite evaluated predictions are
  retained. Backend/configuration exceptions propagate; they are not disguised as
  successful fits or automatically retried with different settings.

### Adapter provenance

The adapter records:

- `caller`: detached caller metadata, isolated so it cannot overwrite generated
  evidence. No completeness or privacy policy is inferred from this metadata.
- `normalization_basis` and `backend` identification.
- `model_configuration`: original model instructions, including initial values and
  bounds; `fitted_model_configuration`: the returned legacy configuration, with any
  indices/caches retained as provenance only. Neither replaces named coefficients
  as the candidate's parameter values. Infinite bounds remain explicit tags here;
  the numerical fitter receives the original numeric bounds unchanged.
- `input_data`: supplied dataset dictionaries or DataFrame records, including rows
  subsequently excluded by the melt cutoff.
- `evaluation`: aligned temperatures, observed Cp, references, synthetic-row mask,
  retained experimental and synthetic point counts, evaluation status, and the
  recomputed objective. The reported optimizer objective remains separately in
  `candidate.objective_value`; it is never silently replaced by the recomputation.
- `optimizer_settings`: method and explicit options, or null for all-fixed runs.

NumPy arrays/scalars are explicitly converted for snapshots, and symbolic model
expressions are converted to text. Nonfinite input/evidence numbers use the contract's
tags, not arbitrary cutoffs or raw nonstandard JSON numbers. No paths, revisions,
reference conventions, or software-version completeness are discovered implicitly.
Extra caller metadata must be convertible to this snapshot format.

Candidate-directory persistence and the BCC fit-only driver are still future stages.
**The existing combined FE scripts remain unchanged and still perform their original
assessment updates when run.** This adapter does not make them fit-only retroactively.
