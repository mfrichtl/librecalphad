# Fixed two-state energy baseline (in memory)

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
Imports are lightweight; scientific dependencies load only on invocation.
The separate `librecalphad-databases` repository owns LCRefState/native generation,
melting and XML review, and offset-trial orchestration.
