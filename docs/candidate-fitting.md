# Candidate-fit result contract

`libreCalphad.fitting` defines an **unapproved candidate**, separate from numerical
fitting, assessment acceptance, and export. This first stage provides in-memory
types and detached dictionary snapshots only. It does not call a fitter, select
datasets, write files, import scientific engines/plugins, update registries or
databases, or change the existing FE scripts.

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
be nonempty. Selection/conversion from the existing fitter is a future adapter's
responsibility; no coefficient names, physics, or FE conventions are discovered here.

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
scientific arrays/scalars must be explicitly converted by a future adapter.
Nonfinite numerical results remain numeric in the candidate for inspection, but
snapshots encode them as `{"kind": "nonfinite", "value": "NaN"}` (or `"Infinity"`/
`"-Infinity"`). Thus even unsuccessful/invalid candidates support
`json.dumps(candidate.to_dict(), allow_nan=False)` without losing the failure.

Provenance accepts finite JSON-compatible metadata (also tuples/mappings, frozen
on construction). Scientific objects, cycles, non-string keys, and raw nonfinite
metadata are rejected. Explicitly encode infinite configuration bounds using the
same tags; these are evidence, not decoded executable model inputs. Infinite bounds
are not infinite coefficients. Raw fitting inputs remain unchanged.

Next stages will add the numerical fitting wrapper, explicit candidate-directory
persistence, and the BCC fit-only driver. Those behaviors are not implemented by
this contract and the existing combined FE workflow remains unchanged.
