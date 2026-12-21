# Candidate-fit result contract

`libreCalphad.fitting` defines an **unapproved candidate**, separate from numerical
fitting, assessment acceptance, and export. The contract types provide in-memory
results and detached dictionary snapshots. The separate `fit_heat_capacity_candidate`
adapter calls the existing numerical fitter on caller-selected data. Neither API
writes files or updates registries/databases. The BCC assessment driver described
below explicitly invokes fitting and saving as separate steps.
The separate `save_candidate` function explicitly writes a new review bundle;
`build_fit_diagnostics` computes descriptive statistics without writing files.
Importing `libreCalphad.fitting` loads no scientific engines or plugins; invoking
the fitting adapter loads its scientific dependencies but not ESPEI/reference plugins.

## Types

- `FitObjective(name, definition, units)` describes the actual objective. State
  weighting, zero handling, and synthetic targets in the definition; no universal
  objective scale or acceptance threshold is inferred.
- `OptimizerDiagnostics(performed, success, status, message, method,
  iterations=None, evaluations=None, model_evaluations=None)` preserves optimizer
  facts. `evaluations` is backend-reported; `model_evaluations` is the measured
  number of combined-model calls during fitting, excluding subsequent prediction
  review (not the number of rows or individual contribution evaluations). Counts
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

The Cp adapter records `xiong_convention: "xiong-2012-eq13"` when fitting or
evaluating an `xiong` model. This denotes the correction in
[pycalphad #752](https://github.com/pycalphad/pycalphad/pull/752); it is not a
coefficient or a fit option. Preserve earlier bundles as historical evidence and
use their recorded software for exact replay.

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
    optimizer_backend="nelder-mead",  # Optional; the unchanged default.
    provenance={"dataset_ids": ["synthetic-cpm"]},
)
assert candidate.outcome == "not_optimized"
```

`fit_heat_capacity_candidate(datasets, models, *, normalization_basis,
provenance=None, optimizer_backend="nelder-mead", parameter_scales=None)`
returns a `CandidateFit`,
without persistence, plotting, export,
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

### Cp model selection

Before fitting, record the physical basis for the selected model and for each
contribution in the assessment's model-selection document. Name the
phase/endmember, the mechanism each term represents, and the evidence that
supports using that form over the intended temperature range. Distinguish
physics-based terms from effective approximations and state the limits of the
approximation. Explain why relevant alternatives were not selected.

Lower residuals and optimizer convergence can help compare physically defensible
models, but neither justifies a model or term on its own. Leave unsupported
models or terms out by default. If the rationale or range of applicability is
ambiguous, or an unsupported term seems necessary, ask the user before
proceeding. This is an assessment requirement, not a check performed by the
fitting adapter. The selection document does not replace the equation in the
fit report.

### Symbolic Cp coefficient binding

For models whose name contains `symbolic`, fitting, candidate predictions, and
`plot_heat_capacity_from_models` resolve coefficients **by their expression names**.
Neither dictionary insertion order nor `free_symbols` enumeration assigns values
to coefficients. String, SymPy, and SymEngine expressions are supported, including
constants without `T`. For example, this declares a constant Cp of 40 on the
model's temperature interval, regardless of coefficient-key order:

```python
models = {"symbolic": {
    "expression": "c+slope*T", "c": [40.0, "fix"], "slope": [0.0, "fix"],
}}
```

Every coefficient appearing in the expression requires a named scalar numeric
value and exactly one `fit`/`fix` instruction. Missing/malformed required
instructions fail before optimization. The reserved `T` denotes temperature;
pressure-dependent expressions containing free `P` are rejected because this Cp
interface has no pressure input. Expression-external metadata, `symbols`, and
`variable_values` caches do not provide coefficient values. Returned compatibility
caches are not authoritative for fitting, prediction, or plotting.

Temperature masks remain lower-exclusive/upper-inclusive. Model preparation keeps
the default `(0, Infinity)` interval; the low-level `_symbolic_Cp` helper retains
its default `(0, 10000)` interval. That helper accepts keyword-only
`coefficients={name: value}`. Its original positional `variable_values` argument
remains a compatibility path using expression free-symbol order excluding `T`;
do not infer named bindings from a positional vector or supply both forms.

This corrects the former positional-binding defect, so affected fits can change
even though the objective, optimizer settings, and bounds are unchanged. Existing
saved fits/benchmarks retain their original evidence and status; they are not
rewritten, refitted, or retrospectively validated. Correct Cp binding alone does
not establish thermodynamic parity. Equivalent named binding for symbolic Gibbs
and reference-state assembly is described in the
[unary export guide](unary-reference-state-export.md#named-symbolic-cp-to-gibbs-binding).

### Two-state Gibbs-difference binding

For `two-state`, `expression` means **the Gibbs difference `delta_G(T)`**, not Cp.
Cp fitting, candidate predictions, plotting, `_twostate_gibbs`, and native `GD`
transfer share expression-named coefficient binding. String, SymPy, SymEngine,
and constant expressions are supported. Actual coefficient symbols are bound
before temperature symbols (including SymPy `T` with assumptions) are canonicalized
for differentiation. Dictionary/free-symbol order, optimizer indices, `symbols`,
and `variable_values` caches do not assign values. Prepared fit indices still
select optimizer coordinates by coefficient name; explicit/default bounds and
optimizer settings are unchanged.

Models require a named value and exactly one `fit`/`fix` instruction for each
expression coefficient. Low-level Cp/Gibbs calls accept either keyword-only
`coefficients={"a": 15000.0}` or legacy named sequences such as `a=[15000.0]`,
without requiring `symbols`. Do not supply both binding forms. Required values
must be finite scalar numbers; missing/malformed values, ambiguous symbol names,
and free `P` are rejected explicitly. Unrelated metadata is ignored. `symbols`
remains accepted for compatibility, not as the coefficient inventory.

```python
from libreCalphad.models.heat_capacity import _twostate_Cp

two_state_cp = _twostate_Cp(
    [300.0, 1000.0], expression="a+b*T+c*T*log(T)",
    coefficients={"a": 15000.0, "b": -5.0, "c": -1.0},
)
```

The equal-degeneracy formulas remain
`G=-R*T*log(1+exp(-delta_G/(R*T)))` and `Cp=-T*d2G/dT2`, including derivatives
of temperature-dependent `delta_G`. Cp supports scalar/shape-preserving array
evaluation. Its existing `nan_to_num` treatment of nonfinite **evaluated Cp** is
retained, not an assurance of numerical/physical validity; rejecting nonfinite
coefficients does not remove that limitation. No zero-temperature limit is inferred.

**TODO — two-state numerical evaluation (separate future change):** replace silent
`np.nan_to_num` substitutions with stable positive-temperature evaluation and
explicit handling of remaining invalid results. Invalid fit evaluations must not
be hidden by finite penalties, dropped rows, or invented Cp values. Define and
test a separate supported `T=0` policy rather than inferring a physical limit from
the current replacement zero. Check fitting, candidate diagnostics, plotting, and
independent G/H/S/Cp consistency before changing this legacy behavior; do not
automatically rewrite or refit saved results.

`_twostate_gibbs(..., ret_expr=True)` still ignores the temperature argument.
With no binding inputs and `symbols=None`, it retains unresolved symbolic output;
numeric evaluation rejects unresolved coefficients. Supplying binding inputs
requires complete named values. The legacy H/S weighted-term helpers remain
supported through this symbolic path. Native `GD` export binds the Gibbs difference
directly (it does not integrate Cp), retains its `[0, 10000)` window, and does not
establish native Model parity or infer compound normalization. Existing scientific
regressions remain; saved fits and live assessment inputs are not rewritten.

### Optimizer selection

`optimizer_backend` selects the numerical routine explicitly: `"nelder-mead"` is
the unchanged default; `"least-squares"` selects the optional TRF backend below.
Unknown values (including `"auto"`) raise `ValueError` before data preparation or
model evaluation, even for
all-fixed configurations. Selection does not depend on phase names. No multistart,
transition profiling, weighting, or scientific-objective changes are introduced here.
The legacy `models.heat_capacity.fit_heat_capacity` also accepts this keyword-only
selection and still returns its original `(raw_result, fitted_models)` pair; the
raw result remains a SciPy result for optimization or a scalar for all-fixed runs.

### Explicit parameter scaling

Both fitting APIs accept `parameter_scales=None` (the unchanged, unscaled default)
or a nested mapping such as `{"einstein": {"theta": 300.0}}`. Supply one finite,
positive, representable numeric scale for **every effective fitted coefficient**,
using model/coefficient names, not optimizer indices. Missing, extra, fixed, or
unrecognized names are rejected before model evaluation. No phase-specific scale
is inferred. An explicit empty mapping is valid only when all coefficients are
fixed. For example, using the synthetic `datasets` above:

```python
scaled_candidate = fit_heat_capacity_candidate(
    datasets,
    {"einstein": {"theta": [250.0, "fit"]}},
    normalization_basis="J/mol/K on the supplied measurement basis",
    parameter_scales={"einstein": {"theta": 300.0}},
)
assert scaled_candidate.provenance["parameter_scaling"]["convention"] == (
    "physical = scale * optimizer"
)
```

The solver coordinates are `z = physical_coefficient / scale`; initial values and
the existing bounds are transformed consistently. Signed infinite bound endpoints
remain infinite. Unrepresentable transformed initial values/bounds (overflow,
nonzero underflow to zero, or collapsed intervals) are rejected, never clipped or
replaced with arbitrary cutoffs. This does not repair legacy bound preparation or
change the meaning of a model's explicit/default bounds.

Models are always evaluated with physical coefficients. Returned named values and
the legacy result's `x` and `final_simplex` vertices are in physical units; simplex
objective values remain unchanged. The unmodified optimizer-coordinate solution
is recorded separately as evidence. Nonfinite failed-fit results retain diagnostics
and strict-JSON tags. Caller mappings and backend-returned objects are not mutated.

Scaling is a coordinate change, not residual weighting or unit normalization. It
preserves the mathematical objective, but changes Nelder–Mead's simplex geometry
and the physical interpretation of coordinate-based stopping tolerances. It may
therefore change the trajectory, termination, and finite-budget result. It is
opt-in, not a demonstrated performance improvement or scientific acceptance.

Internally, `_relative_residuals` and `_heat_capacity_residuals` provide aligned
residual arrays on the existing prepared rows. Matching observed/predicted zeros
contribute zero; nonzero predictions at observed zeros are explicit constraint
violations, not divided by an epsilon. Invalid rows have NaN placeholders and
separate nonfinite-input/zero-violation masks. Their scalar norm is Infinity, never
a finite penalty. Finite-vector solvers must handle or reject these rows,
not silently omit them. For valid rows the norm retains the legacy nonzero-row
summation order, including all synthetic rows and the duplicated final target.

### Optional least-squares backend

```python
ls_candidate = fit_heat_capacity_candidate(
    datasets,
    {"einstein": {"theta": [250.0, "fit"]}},
    normalization_basis="J/mol/K on the supplied measurement basis",
    optimizer_backend="least-squares",
    parameter_scales={"einstein": {"theta": 300.0}},
)
assert ls_candidate.optimizer.method == "trf"
```

This invokes SciPy `least_squares(method="trf")` with the same prepared objective
rows, physical model, bounds, and relative residuals, including matching zero rows.
Its **linear loss** minimizes `cost = 0.5 * sum(residuals**2)`, which has the same
mathematical minimizers as the existing norm on finite admissible evaluations.
The candidate still reports the **relative residual norm**, derived from returned
residuals in the legacy nonzero-row summation order, not the cost or a new model
evaluation. Native cost and residuals are retained separately. The subsequently
recomputed named-coefficient objective remains separate review evidence.

Explicit settings are `jac="2-point"`, `loss="linear"`, `x_scale=1.0`,
`ftol=xtol=gtol=1e-8`, and `max_nfev=100 * number_of_fitted_coefficients`.
Named `parameter_scales` performs the coordinate transform described above;
`None` remains unscaled. There is no automatic Jacobian/phase-based scaling.
This evaluation budget is **not equivalent** to Nelder–Mead's iteration budget or
to a fixed model-call/runtime budget. Measured calls include finite-difference
probes; backend-reported `nfev` and `njev` retain their SciPy meanings. Iterations
remain unknown when not reported, never inferred from function calls.

TRF requires finite initial coefficients within **strict lower < upper bounds**;
use `"fix"`, not equal bounds, for a fixed coefficient. Out-of-bounds initial values
are rejected rather than clipped. SciPy may move a feasible boundary initial point
slightly into the interior. Legacy bound preparation is not repaired or broadened.
Nonempty finite observations are required for optimization. A zero-observation
violation, nonfinite coefficient/prediction/residual/norm, or overflowing arithmetic
at **any initial, trial, or finite-difference probe** raises an actionable `ValueError`.
No row is dropped, epsilon denominator inserted, finite penalty substituted, or
fallback/retry performed. A currently satisfied zero constraint that a probe violates
is unsupported by this backend. Exceptions propagate without manufacturing a candidate.

All-fixed runs bypass the optimizer, retaining the original scalar evaluation and
`not_optimized`/`invalid` outcome rules, including nonfinite or zero-constraint evidence.
Returned unsuccessful or nonfinite optimizer results still become reviewable
unapproved candidates; reported success does not override numerical invalidity.

The legacy API returns a native least-squares `OptimizeResult`: **`fun` is a residual
vector**, `cost` is the half-squared sum, and `x` is in physical units. With named
scaling, Jacobian columns and cost-gradient components are converted to physical
coordinates as well, without mutating the backend-returned object. `optimality`
remains the backend's solver-coordinate metric, not a recomputed physical-coordinate
metric or an acceptance threshold. Verbose output displays the normalized dimensionless
norm. Nelder–Mead's scalar `fun`, return format, settings, and default path are unchanged.

This is a **local** solver: moving magnetic or other fitted branch boundaries can remain nonsmooth,
and convergence does not establish adequate coverage, identifiability, physical
validity, thermodynamic export parity, or acceptance. No superiority or default
change is claimed before the separately reviewed comparative benchmark.
Use the [controlled benchmark helper](heat-capacity-benchmarks.md) for paired
unscaled/scaled Nelder–Mead and scaled TRF comparisons on caller-declared cases.

### Numerical behavior preserved

- The adapter and legacy fitter use the same internal preparation, optimizer runner,
  and named-model update path. Backend results are normalized at the runner boundary;
  the adapter does not interpret SciPy result fields or scalar all-fixed results.
  The default preserves Nelder-Mead, `adaptive=False`, `maxiter=200 * number_of_variables`,
  legacy parameter bounds, model formulas, gas constant, and residual definition.
- Both paths share internal objective-data preparation and combined-Cp evaluation
  helpers. Predictions are evaluated using returned **named coefficient values**,
  not reconstructed from optimizer-vector indices or `variable_values` caches.
  This is numerical reuse, not independent thermodynamic validation.
- Predictions correspond to the **exact objective rows**, sorted by temperature.
  For `melt` these are only the caller-selected solid observations at or below
  the fixed join. The high-temperature anchor is a post-fit constraint.
- Symbolic Cp coefficients are name-bound as described above. Helper-level
  numerical sanitization (such as `nan_to_num` in some model functions) is
  unchanged. Finite predictions do not prove that intermediate calculations were
  finite or physically correct.
- A backend non-convergence result is returned, not discarded. A nonfinite reported
  objective or coefficient makes the candidate invalid. When any coefficient is
  nonfinite, prediction evaluation is skipped, the prediction sequence is empty,
  and that decision is explicit in provenance. Nonfinite evaluated predictions are
  retained. Backend/configuration exceptions propagate; they are not disguised as
  successful fits or automatically retried with different settings.

### Chen–Sundman solid continuation

`melt` implements the metastable continuation of the same solid phase in
[Chen and Sundman (2001)](https://doi.org/10.1007/s11669-001-0027-9),
Eqs. (4)–(5). Supply a fixed positive join `T_melt`, a fixed finite anchor
`T_high > T_melt`, and the total liquid reference `liquid_Cp` at `T_high` in
the same molar basis as the solid data. For example, a model block is:

```python
models = {
    "einstein": {"theta": [420., "fix"]},
    "symbolic_excess": {
        "expression": "a*T + b*T**4",
        "a": [0.006, "fit"],
        "b": [2e-12, "fix"],
        "temp_bounds": [0., 1000.],
    },
    "melt": {
        "T_melt": [1000., "fix"],
        "T_high": [2400., "fix"],
        "liquid_Cp": [46., "fix"],
    },
}
```

Here the temperatures and Einstein temperature are in K, `liquid_Cp` is in
J/(mol·K), and `a` and `b` are in J/(mol·K²) and J/(mol·K⁵), respectively.
The numbers illustrate the instructions; use reviewed inputs for an assessment.
The optimizer uses the same relative residual norm on the retained solid rows:

$$
\left\|\mathbf r\right\|_2,\qquad
r_i=\frac{C_p(T_i)-C_{p,i}^{\mathrm{obs}}}{C_{p,i}^{\mathrm{obs}}}
\quad (C_{p,i}^{\mathrm{obs}}\ne0,\ T_i\le T_m).
$$

Rows have equal weight; observed zero remains an exact zero constraint.
If every solid coefficient is fixed, no optimization is performed. The
continuation adds no synthetic targets or optimized coefficients.

Let \(F(T)\) be the replaceable symbolic part of the solid \(C_p\), and
\(P(T)\) the persistent lattice (Einstein or Debye quadrature), Xiong and/or equal-degeneracy two-state
contributions. The two-state expression is a Gibbs difference. The model
uses \(P+F\) below the join and \(P+q\) above it:

$$
q(T) = A + B(T_m/T)^6 + C(T_m/T)^{12}.
$$

$$
q(T_m)=F(T_m^-),\qquad
q'(T_m)=F'(T_m^-),\qquad
q(T_h)=C_p^{\mathrm{liq}}(T_h)-P(T_h).
$$

\(A,B,C\) have units of heat capacity. They are derived from the returned
solid fit, recorded as named fixed values, and verified for fixed evaluation
and Gibbs export. At the exact join both branches agree to numerical precision;
the objective uses the solid branch and fixed prediction uses the upper branch
as in XML. `melt_continuation` provenance records the constraints, derived
values, and residuals. It is separate from the objective evidence.

Use smooth analytic symbolic terms (arithmetic, powers, `exp` and `log`)
and optional affine offsets. An active Xiong transition at the join is
unsupported. `bcm`, `linear`, numerical Debye, and Holzapfel cannot be
combined with `melt`. See the [Gibbs export rules](unary-reference-state-export.md#chen-sundman-gibbs-export)
for the native window and mask requirements.

Old recipes with fitted `T_melt`, lower-case `a`, `b`, `c`, or legacy
`solid_enthalpy`/`solid_entropy` are rejected. Fit inputs cannot specify
`A`, `B`, `C`. Historical bundles remain evidence for the code revision
that produced them. This model neither blends below the join nor imposes
solid–liquid equilibrium or latent heat.

### Debye quadrature

`debye_quadrature` approximates the normalized Debye acoustic spectrum by
a fixed set of Einstein modes. Choose it instead of the other lattice blocks.
The model treats harmonic lattice Cv as the lattice contribution to Cp;
dilation, electronic and magnetic terms require separate justification.

```python
models = {"debye_quadrature": {"theta": [420., [150., 800.], "fit"], "order": 6}}
result = fit_heat_capacity_candidate(
    datasets, models, normalization_basis="per mole of atoms",
    optimizer_backend="least-squares",
    parameter_scales={"debye_quadrature": {"theta": 400.}},
)
```

`theta` is the positive finite cutoff in K, with default fit bounds
`(1e-6, 2500)` K. Use `[420., "fix"]` without a scale to hold it fixed.
`order` is a required integer 1–64, not a coefficient, scale or instruction.
It is preserved in model provenance and `prepare_fixed_energy_models`.
Use `libreCalphad.models.debye_quadrature.debye_quadrature_modes(theta, order)`
to inspect the derived `theta` and `weights` lists. For Gauss–Jacobi nodes
and weights on [−1,1] with α=0, β=2:

$$
x_i=(z_i+1)/2,\quad w_i=3W_i/8,\quad \sum_i w_i=1,\quad
u_i=x_i\Theta_D/T
$$

$$
C_{\rm lat}=3R\sum_i w_i\frac{u_i^2 e^{-u_i}}{(1-e^{-u_i})^2}.
$$

This integrates the measure 3x² dx on [0,1]. Cp is zero at T=0 and
approaches 3R at high T. Any finite order decays exponentially rather than
as T³ at the cold end. Compare, for example, orders 3, 4, 6 and 8 against
numerical `debye`, measured Cp and integrated entropy. Order one gives
an oscillator at 0.75 ΘD. Do not infer model accuracy from order alone.
The spectrum persists on both sides of `melt` and contributes its actual
Cp at `T_high` to the anchor. See [Gibbs export](unary-reference-state-export.md#debye-quadrature).

### Adapter provenance

The adapter records:

- `caller`: detached caller metadata, isolated so it cannot overwrite generated
  evidence. No completeness or privacy policy is inferred from this metadata.
- `normalization_basis`, `backend` identification, and
  `gas_constant_J_per_mol_K` (sourced from `pycalphad.variables.R`).
- `optimizer_backend`: the requested numerical routine, including all-fixed runs.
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
  `evaluation.model_evaluations` separately counts this named-coefficient prediction
  review (one, or zero when skipped because coefficients are nonfinite).
- `optimizer_settings`: method and explicit options, or null for all-fixed runs.
- `melt_continuation`, for a `melt` recipe: join and high-anchor inputs, the
  derived \(A,B,C\), the replacement value and slope at the join, retained
  Cp at the anchor, and residuals for the three constraints. A nonfinite solid
  optimizer result records why derivation was skipped.
- `optimizer_evidence`, only for a performed least-squares run: native reported cost,
  aligned residual vector, optimality with its solver-coordinate basis, reported
  Jacobian evaluation count (or null), and the objective-conversion convention.
  Nonfinite native cost/residuals make the normalized objective Infinity; supplied
  nonfinite evidence is retained with explicit tags, never replaced with finite data.
- `parameter_scaling`, only when explicitly supplied: the coordinate convention and
  named per-coefficient scales, original physical initial values/bounds, transformed
  initial values/bounds, and reported optimizer-coordinate final values (when run).
  Nonfinite endpoints/failed-fit numbers use explicit tags. These bounds are numeric
  preparation evidence, not inferred physical validity or acceptance requirements.

`candidate.optimizer.model_evaluations` counts only calls during the fit, including
the single all-fixed objective evaluation. It does not replace the backend-reported
`evaluations`; missing reported counts remain unknown. Counting introduces no extra
evaluations. Snapshots include the optional count only when known; older snapshots
without it still construct `OptimizerDiagnostics` with `model_evaluations=None` and
round-trip unchanged, preserving completed-bundle consistency checks. Termination messages,
status, iterations, reported objective, and unsuccessful/nonfinite evidence remain
unchanged. Neither count indicates physical validity or scientific acceptance.

NumPy arrays/scalars are explicitly converted for snapshots, and symbolic model
expressions are converted to text. Nonfinite input/evidence numbers use the contract's
tags, not arbitrary cutoffs or raw nonstandard JSON numbers. No paths, revisions,
reference conventions, or software-version completeness are discovered implicitly.
Extra caller metadata must be convertible to this snapshot format.

## Save a candidate review bundle

```python
from libreCalphad.fitting import save_candidate

# The parent must exist; the new run directory must not.
run_directory = save_candidate(candidate, "review-runs/cp-001")
```

`save_candidate(candidate, output_directory, *, temperature_breaks=(100., 300.,
1000., 2000.), bound_proximity_fraction=0.01, prediction_breaks=(),
model_equations=None)` returns the
directory as a `Path`.
It does **not** fit/re-fit, reconstruct expressions, reevaluate a model, discover
plugins, update assessment inputs, or promote the candidate. It works for converged,
non-converged, all-fixed, and invalid candidates. These controls affect reporting,
not the fitting objective, parameters, or acceptance.

Pass the assessment equation and its symbols, units, fixed/fitted values,
ranges, and objective as plain text in `model_equations` to include them in
both reports. The candidate snapshot is unchanged.

For a known jump, pass its temperature in `prediction_breaks`, for example
`prediction_breaks=(tc,)` for a fitted Xiong term. These finite, increasing
breaks split only the plotted prediction line, leaving a row at the exact
boundary on the lower-temperature branch. They are recorded in
`diagnostics.json` and are separate from the residual bins in
`temperature_breaks`. No temperatures or predictions are inferred.

Each new directory contains:

```text
candidate.json             # Canonical, complete CandidateFit.to_dict() snapshot
diagnostics.json           # Optimizer facts, descriptive metrics, flags, point rows
provenance.json            # Detached candidate provenance
residuals.csv              # Aligned per-point values, masks, residuals, constraints
report.md                  # Human-readable Markdown summary with plot links
report.html                # Standalone HTML summary with all three PNGs embedded
manifest.json              # Completion record, file SHA-256 hashes, software versions
plots/
    cp_fit.png             # Full range and low-temperature detail
    residuals.png          # Signed absolute and relative residuals versus temperature
    parity.png             # Observed versus predicted Cp, with identity line
```

Both reports contain the candidate status, optimizer diagnostics, reported and
recomputed objectives, separate experimental/synthetic metrics, per-reference and
temperature-range residuals, parameter-bound flags, and review limitations.
The HTML report escapes dynamic text and uses inline styles and PNG data URLs;
it needs no JavaScript, network access, or adjacent plot files to display. The
standalone PNG files remain available for the Markdown report and other consumers.
Both reports and all three PNGs are hashed in the completion manifest. HTML is
assembled from the same supplied diagnostics and saved plots, without fitting,
reconstructing models, reevaluating predictions, or changing candidate status.
Unavailable evidence retains explicit placeholders in either format.

Every fitting report must include the exact selected fitting equation in the
report itself, including any piecewise branches or masks actually used. Fitting
and model-review reports must also show the equations for all-fixed, baseline,
corrected, and exported curves where applicable. Parameter names, plots, and
links to code or to the selection document are not substitutes. Define the
symbols, units, applicable ranges, and which parameters were fitted or fixed.
Include the objective and weights when used, and state when no optimization was
performed. If the generic bundle summaries do not show the model equations,
provide a separate assessment report with the equations; do not treat the
generic summaries alone as the fitting report or modify a completed bundle.

Completed older bundles are immutable: do not add HTML to them or rewrite their
manifests. To review an existing candidate in HTML, create a separate report-only
directory from its hash-verified saved diagnostics and plot bytes, retain/copy the
original Markdown and PNGs, and record source manifest/file hashes and the
report-only role in a new manifest. Do not refit, reinterpret historical evidence,
or count this report derivative as a new fitting candidate.

All JSON is strict, with nonfinite numerical evidence encoded using the existing
tags. CSV carries those tags as JSON text in a cell and unavailable values as blank
cells. `candidate.json` round-trips to the dictionary snapshot, **not** to executable
model inputs; no decoder turns nonfinite tags into coefficients or bounds.

Software versions include Python and the installed numerical/plotting distributions;
unavailable distribution metadata remains null. Version collection does not import
ESPEI or the reference plugin. Git revisions, data hashes, and scientific reference
conventions are not inferred; supply assessment-specific provenance explicitly.
Saving duplicates the supplied input evidence in candidate/provenance snapshots;
do not supply credentials or private paths as metadata.

The separate [fixed two-state energy baseline](energy-baselines.md)
prepares named candidate coefficients for energy work and evaluates the two-state
G/H/S/Cp contribution without refitting Cp, enabling export, or approving results.

### Candidate artifact retention

This is a **workflow policy**, not automatic behavior of fitting, `save_candidate`,
trial, or integration APIs. Save new candidate artifacts in the appropriate
`<database>_validation/` folder of the assessment repository, under the existing
assessment subfolder where applicable. Use a new run directory
for each bundle, separate from source inputs. Do not commit generated results
unless explicitly requested. This policy does not by itself authorize moving or
deleting existing artifacts.

- **During active fitting, unless the user directs otherwise:** retain the **three
  most recent complete candidate bundles for each phase**, counted independently for
  Cp and Gibbs energy and for each ordered endmember and declared basis/reference
  context. If fewer exist, retain all of them. Use the declared target, not an
  element name or directory prefix, to group candidates. Model revisions for the
  same target/type are successive candidates, not extra retention quotas.
- Use the recorded run sequence or creation chronology, not objective value,
  convergence status, filesystem modification time, or lexical folder ordering.
  Complete failed, non-converged, and all-fixed candidates occupy history slots
  just like converged candidates. If chronology or ownership is ambiguous, ask.
- Save every run in a new directory. Rotate older surplus folders only **after**
  the new bundle has its completion manifest, no `.incomplete` marker, and verified
  hashes. A failed/partial save must not evict prior candidates. Keep incomplete
  evidence for separately scoped review/cleanup rather than silently deleting it.
- **On the user's explicit promotion decision:** record the target thermodynamic
  dictionary and selected Cp/Gibbs paths, then reduce that target's active candidate
  history to **one most recent selected Cp folder and one most recent selected
  Gibbs folder**. Verify that the Gibbs result derives from the retained Cp fit.
  If the newest folders are incompatible or differ from the user's selection, ask
  which pair to retain; never replace a selected fit merely to satisfy recency.
  Baseline/corrected stages inside one Gibbs trial folder are one candidate, not
  separate history slots. Convergence, a completed review, or a preview does not
  trigger promotion cleanup or authorize live dictionary/registry installation.
- Before any scoped cleanup, inventory the exact generated folders and dependencies
  of retained candidates, trials, implementations, and integration receipts.
  **Pin required older folders** until they can be safely archived or consolidated
  with provenance, hashes, and downstream inputs still usable. Report these
  exceptions to the normal count; never delete a required source just to meet it.
  Consolidation must use new verified outputs, not edits to completed bundles or
  automatic refitting. Remove surplus folders as whole bundles only, never selected
  files within a retained hash-verified bundle.
- Limit rotation to known generated fitting candidates for the active target/type.
  Source datasets/models, live dictionaries/registries, unrelated targets, benchmark
  experiments, scientific/audit reports, and integration receipts/backups are not
  candidate-history cleanup targets. Ask before cleanup if scope, dependencies, or
  archival safety cannot be established.

The `librecalphad-databases` repository owns Gibbs trials and staged integration.
Retention does not change numerical outcomes, scientific acceptance, immutable
bundle contents, or existing API no-overwrite/failure-preservation contracts.

### Fit-quality statistics

`build_fit_diagnostics(candidate, *, temperature_breaks=...,
bound_proximity_fraction=...)` is the pure report builder used by the saver.
It reads only the adapter's declared `legacy_objective_rows` evidence. It does not
guess observations or row alignment from arbitrary candidate provenance.

- **Separate scopes:** experimental observations, synthetic targets, and all
  objective rows. Synthetic targets never count as independent measurements.
- **Absolute and relative errors:** signed bias, MAE, RMSE, median absolute error,
  and maximum absolute error, with usable-point counts. Absolute errors retain the
  caller-declared Cp basis; relative metrics are fractions, while plots use percent.
- **Per-reference and temperature-bin summaries:** experimental metrics and shares
  of the experimental squared-relative-error objective expose which sources and
  ranges dominate. Synthetic metrics are separate for every temperature bin.
  Default bins are below 100 K, [100,300), [300,1000), [1000,2000), and 2000 K upward;
  supply any finite strictly increasing list/tuple of breaks, including an empty
  sequence for one unbounded bin. Null outer endpoints mean unbounded ranges, not
  missing bounds or thermodynamic model windows. Nonfinite temperatures have explicit
  unbinned counts and are omitted from temperature plots/bins.
- **Observed-zero constraints:** matching zeros contribute zero to the objective;
  nonzero predictions at observed zero contribute Infinity. Both counts are explicit.
  Relative descriptive metrics and relative plots exclude all observed zeros,
  rather than silently dividing by zero or inventing a relative residual of zero.
- **Parameter review:** named initial/final values, requested/effective fit/fix
  instructions, and proximity to **explicit finite configured bounds**. The default
  near-bound threshold is 1% of the bound span (configurable from 0 to 0.5). Flags
  distinguish outside, at/near lower/upper, and interior. Fixed parameters, missing
  bounds, unbounded bounds, and unavailable configuration remain `not_checked`.
  Backend-default/effective optimizer bounds are not recorded by the adapter, so
  they are **not inferred or claimed checked**. The report still recognizes
  requested-fit parameters fixed by the backend in historical bundles.
- **Objective comparison:** reported, adapter-recomputed, and diagnostic-recomputed
  norms are retained separately. Numerical differences are evidence, not an automatic
  acceptance policy. No optimizer outcome or objective value is silently rewritten.

Missing/invalid alignment gives unavailable metrics rather than truncated rows or
zero errors. Nonfinite predictions remain in the evidence; descriptive statistics
use finite residuals only and explicitly report partial coverage/counts. A missing
or empty group has null metrics and objective shares, never a perfect-fit score.
If the total experimental objective is zero, unavailable, or infinite, its fractional
contributions remain null. No unavailable metric is converted to a pass.

### Plot interpretation and limitations

In all model-versus-experiment figures, draw fits and other model predictions as
lines and experimental data as unconnected points. Use distinct line styles for
multiple prediction series and break lines at known discontinuities or gaps in
prediction coverage. Use points for observations in residual and parity panels,
and distinguish synthetic targets from experiments (for example, with gray
crosses). Cp panels join **stored objective-row predictions**; this is not a
smooth dense-grid model evaluation or a check of branch continuity. The
low-temperature detail uses the first configured temperature break (or 100 K
when no breaks are supplied).
Finite-pair coverage and the unapproved candidate outcome appear on each figure.
Unavailable predictions/diagnostics produce labeled placeholder panels, not fake
curves or zero residuals. PNGs use an explicit Agg canvas without changing pyplot's
backend/global figure registry; scientific imports remain deferred until plotting.

These are **unweighted, in-sample descriptive diagnostics**, not uncertainty
estimates, confidence intervals, goodness-of-fit significance tests, identifiability
checks, independent validation, thermodynamic parity, or scientific acceptance.
No R², AIC, or reduced chi-square is invented without a suitable statistical model.
Inspect per-reference/temperature behavior and constraint/bound flags, not just a
single norm. Candidate coefficients and the legacy objective remain unchanged.

### Completion and failure safety

An exclusive directory creation refuses existing directories (including empty
ones), files, and symlinks. The saver does not create missing parents or overwrite
earlier runs. Validation precedes directory creation. A `.incomplete` marker is
written before bundle files; individual JSON files use atomic writes. The completion
manifest is written after every report/plot and hash is ready, then the marker is
removed. **A complete bundle requires both `manifest.json` and absence of
`.incomplete`.** Completion describes the bundle, not fit quality or approval.

On a write or plotting exception, the exception propagates and the partial directory
and any written evidence remain for inspection. A marker (when successfully written)
or a missing completion manifest identifies an incomplete run. A failure removing
the marker also leaves the bundle incomplete even if a manifest exists. The saver
never deletes/reuses such directories; retry in a new directory. Publication is not
an all-or-nothing directory transaction. `load_candidate_snapshot(directory)` verifies completion, listed file hashes,
and numerical validity and returns the JSON snapshot without fitting or approving
it. It accepts both Markdown-only and HTML review bundles. A numerically valid
non-converged candidate still requires a separate downstream acknowledgment.


## Assessment workflows

The Fe/C drivers and their narrow dataset readers live in `librecalphad-databases`.
That repository also owns disposable LCRefState/native generation, review,
and scoped integration. Those steps never run as part of fitting or saving.
