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
`offset.HM`/`enthalpy`, `offset.SM`/`entropy`, `HM_increment`, and `SM_increment`
become zero; `offset_resets` records their
previous and new values. Duplicate aliases and malformed increment values are
rejected. Missing optional terms are not inserted. With `False`, their saved values
are retained. Neither choice changes the saved named Cp coefficients. For
[Chen–Sundman `melt`](candidate-fitting.md#chen-sundman-solid-continuation),
preparation keeps and verifies the derived `A`, `B`, `C` from the candidate.
The Gibbs builder determines the continuity constants. The returned models are
configuration objects: infinite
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

## Linear molar-volume contribution for energy fits

`libreCalphad.models.energy.volume_gibbs(molar_volume)` builds the symbolic
contribution used by pycalphad's nonmagnetic, incompressible volume model:

\[
\begin{aligned}
\Delta G_V &= (P-P_r)V_r(T), & P_r &= 101325\ \mathrm{Pa},\\
\Delta S_V &= -(P-P_r)\,V_r'(T),\\
\Delta H_V &= (P-P_r)[V_r(T)-T V_r'(T)],\\
\Delta C_{p,V} &= -T(P-P_r)\,V_r''(T).
\end{aligned}
\]

Supply \(V_r\) as a positive constant or a trusted expression of \(T\) in
K with coefficients and composition already substituted. Pressure \(P\)
is absolute in Pa. Derivatives are at fixed pressure and composition.
For a native `V0`/`VA` model, compute \(V_r=V_0\exp(VA(T))\) on the same
molar basis as the energies. For example, divide a formula-unit `V0`
by the number of occupied atoms per formula unit to obtain an atom-basis
volume at an explicit endmember. The helper does not normalize \(V_r\).
With volume in \(\mathrm{m^3/mol}\), \(G,H\) are in J/mol and
\(S,C_p\) in J/(mol K) on that same basis. All corrections are zero at
\(P_r\); for constant \(V_r\), only \(G,H\) change off-reference. Use
this approximation within the range of the supplied volume model and
where compression can be neglected.

For the affine offset fitter, supply the fixed volume and a `pressure`
on each observation row. Each `predicted` value must already be on the
declared reference and molar basis and exclude the volume work:

```python
from libreCalphad.fitting.offsets import fit_thermochemical_offsets

# Synthetic example, amounts are per mole of atoms.
review = fit_thermochemical_offsets(
    [
        {"output": "HM", "temperature": 1600.0, "pressure": 2e6,
         "observed": 25300.0, "predicted": 25000.0},
        {"output": "SM", "temperature": 1600.0, "pressure": 2e6,
         "observed": 65.2, "predicted": 65.0},
    ],
    scales={"HM": 1000.0, "SM": 1.0},
    reference_convention="fixed enthalpy zero and absolute entropy",
    normalization_basis="per mole of atoms",
    molar_volume="7e-6*exp(5e-5*T)",
)
```

The fit minimizes the same weighted squared residuals after adding the
fixed volume contribution to each baseline prediction. `DH`/`DS` use
the difference of the corresponding contributions at the two
temperatures and the **same row pressure**, with zero affine-offset
sensitivity. Evidence records the original prediction, pressure,
added contribution, and symbolic Gibbs term. Volume-only evaluation
does not optimize anything; the fitter optimizes only \(\Delta H,\Delta S\).
Omitting `molar_volume` retains the supplied predictions, including ones
already evaluated with native pycalphad volume terms. Do not include the
fitting-only expression in a reference-state export alongside native
volume parameters. The helper adds no magnetic volume or compressibility.
