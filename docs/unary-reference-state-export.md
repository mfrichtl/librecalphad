# Exporting fitted unary endmembers through ESPEI

## Scope and responsibilities

Unary endmembers are implemented as ESPEI reference states using the companion
[librecalphad-refstates repository](https://github.com/mfrichtl/librecalphad-refstates).
They are not exported merely by copying all fitted numbers into database
parameters. The existing architecture has two coordinated channels:

| Channel | Owner | Responsibility |
|---|---|---|
| Fitting inputs and results | librecalphad | Fit experimental CPM with `libreCalphad/models/heat_capacity.py`; review fitted models and diagnostics. |
| Reference-state registry | librecalphad-refstates, `LCRefstates.json` | Store approved model dictionaries and stable-phase symbol aliases. |
| Gibbs expression builder | librecalphad, `libreCalphad/models/energy.py` | `create_espei_custom_refstate_stable` builds the non-native Gibbs terms used for both stable and other phase entries. |
| ESPEI plugin | librecalphad-refstates, `refstate.py` and `setup.py` | Register `LCRefState` and construct the three dictionaries consumed by ESPEI. |
| Native model parameters | librecalphad, `libreCalphad/databases/db_utils.py` | `upsert_db_param_from_models` supplies native pycalphad contributions in a seed database. |
| SER metadata | librecalphad-refstates, `LCSERparams.json` | Supply reference phase, molar mass, and reference H/S metadata. |

This document describes the implemented data flow and recommended review process.
It does **not** imply that the currently known Cp export mismatches have been fixed
or that existing assessment outputs have been accepted.

The separately invoked [thermochemical trial workflow](thermochemical-trials.md)
now implements disposable stable-unary plugin/native generation, joint affine H/S
calibration, and experimental/export/XML diagnostics. It copies the caller-selected
plugin and resources for fresh-process discovery without changing the installed
registry. It is deliberately narrow and does not provide live promotion or establish
scientific acceptance, SER conventions, or thermodynamic parity automatically.

### Weighted Einstein registry term

The reference-state builder accepts an explicit
`"weighted_einstein": {"theta": [...], "weights": [...]}` block. Temperatures
in kelvin and dimensionless weights must be aligned, positive, and finite;
the weights must already sum to one. The expression is
\(3RT\sum_i w_i\log(1-\exp(-\theta_i/T))\), with no zero-point energy and
no native `THETA` record. Optional symbolic Cp terms and affine offsets are
assembled in the same reference; native Einstein, magnetic, two-state,
and melting combinations are not supported by this path. An existing
native `THETA` must not also contribute to a weighted Einstein endmember.

This is a registry input representation, not a new Cp fitter or support
for weighted modes in the existing Fe trial/transfer commands. Graphite's
[review procedure](../libreCalphad/databases/LC-steels_validation/C/README.md#pre-calibration-energy-review)
verifies and maps the saved named Cp coefficients and checks a fresh,
isolated ESPEI run and XML round-trip. The weighted term is active for
`0 < T < 10000 K`; the current XML serializer reloads its lower endpoint
as inclusive. Do not evaluate it at exactly 0 K: use the explicitly declared
analytic positive-side limits instead. Raw expression bounds do not establish
the validity of extrapolated pycalphad predictions.

For a weighted-Einstein Cp fit with the smooth quartic crossover, supply
`"quartic_crossover": {"a": ..., "b": ..., "Ts": ...}` instead of a symbolic
Cp block. These are named scalars in J/(mol·K²), J/(mol·K⁵), and K,
respectively, with `Ts > 0`. Only the weighted modes and an optional affine
offset may accompany this block. It integrates
\(aT+bT^4/(1+(T/T_s)^4)\) in real functions on the same window, with thermal
\(H(0^+)=S(0^+)=0\) before offsets. `Ts` is a smooth crossover, not a
Piecewise boundary or melting anchor. The generic symbolic integrator is
unchanged; it does not handle this quartic's `RootSum` antiderivative.
The registry block does not itself verify Cp lineage, set SER metadata, or
authorize use of a fit as a live reference state.

### Acoustic–Einstein registry term

`"acoustic_einstein": {"a": ..., "b": ..., "c": ..., "k": ..., "v": ..., "w": ...}`
exports the fixed diamond Cp recipe via real analytic antiderivatives. With
\(x=T/(1000\,\mathrm K)\) and \(E(z)=z^2 e^{-z}/(1-e^{-z})^2\), its Cp is
\(24.943416 [w(x^2/(x^2+a^2))^{3/2}+
(1-w)(vE(b/x)+(1-v)E(c/x))+kx^4/(1+x^3)]\) in J/(mol·K). The mode scales and
weights are named directly, with \(a>0\), \(0<b<c\), \(k\ge0\), and both
weights in \([0,1]\). Before the optional `offset` (`HM`, `SM`), the
thermal limits \(H(0^+)\) and \(S(0^+)\) are both zero. There are no native
terms or zero-point energy in this export. Only the optional affine offset
may accompany the block.

The XML interval is `[0, 10000)` K; use analytic limits at exactly 0 K.
The export interval is not evidence of fit coverage or a melting boundary.
The fitted mode temperatures are retained in the registry; exponent constants
use XML precision in the generated expression. This registry representation
does not add support to the generic symbolic integrator or Fe trial commands.

## Scoped transfer and audits

The subsequent [endmember implementation layer](endmember-implementation.md) now
supports scoped transfer into a full-database review copy, with a stable-unary trial
producer and an endmember-generic transfer contract. It regenerates through the
staged plugin, preserves unrelated raw records, inventories shared-symbol effects,
and checks the full XML round-trip. It still does not install/promote live outputs.

The [endmember audit report API](endmember-export-audit.md) is the reusable
reporting foundation for this workflow. It supports compound as well as unary
endmember identities. Separate read-only adapters compare selected fitted models
with a supplied stored registry, then registry-derived expressions with supplied
loaded reference dictionaries. Native adapters compare direct seed parameter
records and selected phase hints. Keys, bounds, normalization bases, and comparison
conventions are explicit; plugins are not imported/reloaded automatically.
Effective Model contributions and thermodynamic comparisons are not yet validated.
The [audit user guide](../libreCalphad/examples/endmember_export_audit/README.md)
explains how the FE driver joins these adapters using explicit file inputs and a
declared scope. Its CLI does not import/reload the plugin or ESPEI; runtime
dictionaries must be supplied by a calling process. The example plan is not a
vetted live export or approval policy.

Two-state `GD` transfer shares the expression-named binding used by Cp and Gibbs
evaluation; see the [two-state binding contract](candidate-fitting.md#two-state-gibbs-difference-binding).
It stores the supplied Gibbs difference, not an integrated Cp or the complete
two-state Gibbs contribution. Cache entries are not coefficient authority. This
does not change native activation, temperature windows, or establish Model parity.

## Plugin contract and key mapping

`setup.py` registers the entry point `LCRefState = refstate` in the
`espei.reference_states` group. At import time, `refstate.py` reads the two JSON
files beside the installed module and creates:

- `LCRefStateStable`: element name to stable reference Gibbs expression.
- `LCRefState`: `(element, phase)` to the phase's reference Gibbs expression.
- `LCRefStateSER`: element name to SER metadata.

For Fe, the intended registry layout is:

| `LCRefstates.json` key | Value | Plugin destination |
|---|---|---|
| `FE` | Approved BCC model dictionary | `LCRefStateStable["FE"]` |
| `FE-BCC_A2` | String `"GHSERFE"` | `LCRefState[("FE", "BCC_A2")]`, referring to the stable function |
| `FE-FCC_A1` | Approved FCC model dictionary | `LCRefState[("FE", "FCC_A1")]` |
| `FE-LIQUID` | Approved liquid model dictionary | `LCRefState[("FE", "LIQUID")]` |
| `FE-GAS` | Approved gas model dictionary, when exported | `LCRefState[("FE", "GAS")]` |

These are required mappings for the phases being exported, not an assertion that
the current registry contains every row. A phase entry is the reference Gibbs
expression ESPEI should assign to that phase's unary endmember. It is **not** an
automatic difference from BCC: ESPEI does not add `GHSERFE` to a model dictionary's
expression unless that expression explicitly contains the symbol. The stable-phase
alias prevents duplicating the stable expression.

The fit artifact has a different shape: `_fitted_params.json` contains models at
`["FE"]["BCC_A2"]`, `["FE"]["FCC_A1"]`, etc. Select and review each model before
mapping it into the plugin registry; do not copy that outer nesting into
`LCRefstates.json`.

`upsert_custom_refstate_json` is the existing registry-writing helper. With
`phase=None`, it writes the bare element key; with `phase="FCC_A1"`, it writes
`FE-FCC_A1`. It also stores fit provenance as `Cp_fits.x` and `Cp_fits.RSE` when
given the fit result. It does not create the stable-phase alias, update SER
metadata, export native parameters, or validate the resulting database.

## Which parameters go where

| Model or fields | Current channel and required interpretation |
|---|---|
| `einstein.theta` | Native `THETA=ln(theta)`, not theta itself. Do not also add the full Einstein Gibbs term to the reference state. |
| `xiong.beta`, `Tc`, `Tn` | Native `BMAGN`, `TC`, `NT`. Verify that the correct magnetic model is enabled by the phase hints and that stale parameters do not activate another branch. |
| `xiong.p` | Currently skipped by the native exporter. pycalphad uses a phase-wide structure-factor hint; this is an unresolved export limitation, not optional fit metadata. |
| `two-state.expression` and coefficients | Native `GD`, after substitution by coefficient name. `GD` is the Gibbs difference between states, not their enthalpy difference. |
| `symbolic`, `symbolic_LT`, etc. | Reference-state Gibbs terms obtained by integrating Cp, honoring temperature bounds. |
| `melt.T_melt`, `a`, `b`, `c` | Piecewise reference-state Gibbs correction. The total Cp must follow the fitter's melt masking, not simply add all models above melting. |
| `offset.HM`/`SM` or `enthalpy`/`entropy` | Reference-state term `H0-T*S0`, counted once with an explicit reference convention. |
| `melt.solid_enthalpy`, `solid_entropy` | Legacy affine terms that cancel in the current continuity-matched melt construction. Do not introduce them as extra offsets without defining their intended role. |
| `melt.liquid_Cp` | A fitting target used to determine the melt constant, not an extra additive database contribution. |
| `fit`/`fix`, bounds, optimizer indices, `symbols`, `variable_values`, `Cp_fits.*`, `HM_increment`/`SM_increment` | Instructions, derived values, or provenance; not independent thermodynamic contributions. Preserve provenance, but derive expressions from named coefficients. |

The reference-state builder deliberately omits native Einstein, magnetic, and
two-state Gibbs terms. Therefore, successfully loading the plugin does not prove
that all fitted physics has been exported. Conversely, adding these full terms to
the reference state without accounting for the native model would double count
them. Any future endmember-specific compatibility correction belongs in this
coordinated reference-state/native-parameter design, not in an unrelated parallel
unary export path.

Keep the current Debye export rejection. Numerical Debye energies do not make
their integral expressions compilable by the installed pycalphad backend, and a
Debye theta cannot be used as an Einstein `THETA` parameter. Do not assume other
unsupported lattice models are exported just because a registry accepts their keys.

### TODO: Improved low-temperature lattice model in pycalphad

Implement an improved low-temperature lattice model in pycalphad and connect it
to the coordinated librecalphad fitting/native export workflow. The current
single-Einstein model is inadequate for the low-temperature Fe BCC Cp shape;
the user has identified this as deferred model work, not a reason to keep tuning
the present magnetic fit against those residuals.

- Select and document the replacement model and its low-temperature limits;
  do not assume the existing Debye export rejection has been resolved.
- Provide consistent G/H/S/Cp, compatible native representation and backend
  evaluation, and explicit normalization and reference conventions.
- Check independent formulas, branchwise derivatives, low-temperature behavior,
  and fitted/native Cp parity before and after XML round-trip.
- Keep this separate from the current magnetic-peak review. No model switch,
  objective/weight change, historical refit, or live installation is authorized
  by this TODO; preserve existing completed candidates and export safeguards.

## Named symbolic Cp-to-Gibbs binding

`create_espei_custom_refstate_stable` passes symbolic Cp coefficients by name to
`energy._symbolic_gibbs`, rather than constructing positional vectors. String,
SymPy, and SymEngine Cp expressions are supported, including constants with no
`T`. The builder reads the first scalar value of each expression-named coefficient
sequence (`[value]` and the existing fit/fix instruction lists remain supported).
It does not use optimizer indices, `symbols`, `variable_values`, or unrelated
metadata as thermodynamic values. Missing/malformed required coefficients and
nonfinite values are rejected; a free `P` is unsupported because the interface
does not accept pressure. Every symbolic model still needs explicit `temp_bounds`.

For direct evaluation, use a named scalar mapping:

```python
from libreCalphad.models.energy import _symbolic_gibbs

gibbs = _symbolic_gibbs(
    300.0,
    Cp_expression="c+slope*T",
    coefficients={"c": 40.0, "slope": 0.0},
    temp_bounds=(0.0, 1000.0),
    ret_expr=True,
)
```

The helper retains its positional arguments and adds keyword-only `coefficients`.
Supply either the named mapping or the compatibility `variable_values` vector,
never both. The vector follows the input expression's **SymPy** free-symbol order
excluding `T`; it is not a name-binding contract. Numerical evaluation accepts a
scalar or temperature array and preserves array shape. `ret_expr=True` still uses
the supplied **scalar temperature as a branch selector**; it does not substitute
that temperature into the returned expression. This differs from helpers whose
symbolic mode ignores the temperature argument.

Integration retains `H=integral(Cp dT)`, `S=integral(Cp/T dT)`, and `G=H-T*S`, with
named coefficients substituted after integration. For constant Cp `c`, this gives
`G=c*T*(1-log(T))` on a positive-temperature interval. There is no new H/S anchor,
SER correction, or automatic integration-constant/continuity adjustment between
symbolic intervals. Explicit affine offsets remain separate. Symbols named `T`,
including SymPy symbols with assumptions, denote the integration temperature.

Temperature policies are unchanged: the helper is lower-exclusive/upper-inclusive;
the reference builder keeps its existing critical-temperature branch selection,
lower-inclusive/upper-exclusive outer Piecewise masks, and zero fallback. Signed
numeric infinite endpoints remain infinite, not arbitrary finite cutoffs. A zero
from masking is not a physical zero-temperature limit. Also, pycalphad Model may
extrapolate beyond outer expression bounds; a stored fallback is not a guarantee
of Model property validity outside the declared review domain. Review exact and
one-sided internal boundaries separately from domain extrapolation.

`models.utilities.identify_variables` remains unchanged as a legacy positional
utility, but is no longer used by production Cp/Gibbs evaluation. This correction
does not rewrite completed trials, regenerate databases, refresh a loaded plugin,
or approve installed references. It preserves the coordinated
LCRefState/native architecture and the Debye export safeguard.

## SER metadata and reference conventions

`LCSERparams.json` contains entries such as:

```text
FE: {phase, mass, H298, S298}
```

These values describe the reference convention used by the database and ESPEI.
They are not synonymous with `offset.HM` and `offset.SM`, and changing them does
not itself add `H0-T*S0` to Gibbs energy. Do not replace them with the current
model's calculated H/S merely to make a discrepancy disappear. First establish
the intended convention and compare measurements on the same basis; DH/DS
increments cannot determine an arbitrary absolute offset.

The standalone Xiong energy helpers use a magnetic ground-state reference that
differs from pycalphad's native magnetic reference. Resolve that affine reference
difference explicitly before combining expressions or calibrating offsets.

### Magnetic Cp and G/H/S convention

`_xiong_Cp`, `_xiong_gibbs` (numeric and symbolic), `_xiong_entropy`, and
`_xiong_enthalpy` follow the installed native pycalphad Xiong low-branch
coefficient placement. This establishes implementation compatibility, not an
independent verification of the published formula. With
`tau=T/Tc`, `A=R*ln(beta+1)`, `B=0.63570895*(1/p-1)`, and
`D=0.33471979+0.49649686*(1/p-1)`, the ground-state-referenced low branch is:

```text
G = -A*T/D * (B*(tau**3/6 + tau**9/135 + tau**15/600) + tau**21/1617)
S =  2*A/D * (B*(tau**3/3 + tau**9/27 + tau**15/75) + tau**21/147)
H = G + T*S
```

The last term is **outside** the `B` multiplier. The high-temperature branches
and ground-state reference convention are unchanged. Specifically,
`G_ground=G_native-G_native(0+)-T*G_native'(0+)`, where
`G_native(0+)=-A*0.38438376*Tc/(p*D)` and `G_native'(0+)=A`.
The helpers have zero G/H/S at zero temperature; this does not establish that
direct native masked-expression evaluation at `T=0` is defined. Cp comparisons
are on positive temperatures with an explicit gas-constant convention. For a
single NT contribution, use its positive Neel temperature as the energy helpers'
`Tc` argument; their signatures do not infer the native parameter type.

Branchwise, `Cp=-T*G''=H'=T*S'`. Exactly at `Tc`, the helpers select the low
branch. **Native G/H/S branches are not made continuous**: their endpoint
differences are not solely coefficient-rounding errors. For example, with
`p=0.25`, `beta=0.7`, `Tc=67 K`, and the fitter's gas constant, high-minus-low
endpoint differences are approximately `delta_G=-0.0909012 J/mol`,
`delta_H=1.90899 J/mol`, and `delta_S=0.0298491 J/(mol K)`. Do not interpret
these preserved implementation jumps as approved latent heat or physical
transition behavior. Integrating branchwise Cp across the transition must
explicitly account for the H/S jumps to reproduce these helpers; Cp values do
not include a delta contribution. A high-branch affine continuity correction
would preserve branchwise Cp but change native energy/entropy agreement and
requires a separate decision.

`test_energy.py` retains derivative, zero-limit, and quadrature checks, including
explicit endpoint jumps rather than the former near-continuity assumption.
`test_magnetic_cp_parity.py` independently compares actual native Gibbs branches
and their derived G/H/S/Cp, with declared reference and gas-constant conversions.
Synthetic magnetic Cp fixtures use the corrected formula. Historical candidate
and baseline bundles are unchanged; they are not revalidated or refitted by this
code correction. Native parameter transfer, phase hints, SER, and live registries
are not changed by updating these helpers.

#### TODO: Investigate the magnetic model near the Curie peak

For Fe BCC candidate `fe-bcc-003`, fitted `Tc` is about 1042.29 K, and a
fixed-coefficient scan did not find a better peak location. The fitted total Cp
is about 64.6 J/(mol K) at `Tc` and drops by about 2.28 J/(mol K) immediately
above it, while several nearby measurements reach 84–90 J/(mol K) on the
declared measurement basis. Investigate the branch discontinuity and the
peak-versus-flank shape separately; moving `Tc` alone does not address either.

- Compare the published model, pycalphad's native implementation, and the
  near-peak data before deciding which one-sided limits or transition behavior
  to target. Distinguish the Cp jump from the G/H/S endpoint differences.
- Treat any change to the native model or its phase-wide structure-factor hint
  as a separate proposal with downstream checks for other endmembers and alloys.
  Ordinary parameter fitting retains the native branch form and fixed BCC
  `p=0.37`.
- If considering an additional Gibbs-energy term without changing pycalphad,
  define its scope and reference convention, derive H/S/Cp from it, and check
  for double counting and shared-symbol effects. An affine H/S adjustment has
  zero branchwise Cp and cannot remove the Cp jump or sharpen the peak.
- Validate one-sided and exact-boundary G/H/S/Cp, fitted/native parity, and XML
  round-trip behavior in disposable outputs before considering any adoption.

This TODO does not change the model, fitting objective, candidate, or live database.

## Recommended staged workflow

1. **Fit and review.** Fit experimental CPM in librecalphad. Retain the full model
   dictionary, input data references, and optimizer diagnostics separately from
   assessment inputs. Saving an unconverged fit is not approval to promote it.
2. **Stage a coordinated export.** After approval, map the relevant unary models
   into `LCRefstates.json`, maintain the stable-phase alias, and export native
   parameters for the exact unary constituent arrays in a disposable seed
   database. Preserve unrelated elements, phases, and registry entries. Update
   SER metadata only when its convention has been established and approved.
3. **Start a fresh generator process.** Finish registry writes before importing
   the plugin or ESPEI in the process used for generation. Select
   `generate_parameters.ref_state: LCRefState` in the ESPEI configuration.
4. **Check the seed, not just the plugin.** Inspect existing reference symbols,
   unary parameters, SER metadata, phase hints, and normalization. Use a seed
   with the intended phase definitions and native parameters, not blindly a
   previously generated assessment. Do not discard unrelated seed content or
   overwrite production databases to force a refresh.
5. **Generate into separate output.** Use ESPEI to assign the plugin reference
   expressions to unary endmembers and perform the requested parameter
   generation. Keep this output separate from source inputs until reviewed.
6. **Review export and experimental agreement before calibration.** Put the
   fitted-versus-exported Cp check (before and after XML save/reload) and
   experimental comparisons in the
   [same baseline review](thermochemical-trials.md#combined-pre-calibration-review).
   Keep export differences separate from experimental residuals. Check individual
   contributions, exact and one-sided magnetic/melt boundaries, symbolic bounds,
   and a declared positive-temperature domain. Review G/H/S references and
   select eligible anchors before fitting offsets separately. Repeated export
   should not duplicate contributions or alter unrelated endmembers. Unary
   validation is not validation of alloy mixing.

The installed plugin currently reads JSON from its own source/module directory;
it has no staging-directory command-line option. The thermochemical trial uses a
disposable source/resource copy with entry-point metadata for a separate registry.
Do not assume changing the working directory redirects these resources.

### Two independent stale-data hazards

**Import-time caching:** `refstate.py` builds its dictionaries when imported.
ESPEI then binds those dictionaries into `espei.refdata`. `reload(espei)` does
not rebuild the plugin dictionaries or update an already generated database.
A fresh generation process is the preferred reproducible approach. If an
interactive refresh is implemented, it must refresh both the plugin and ESPEI's
reference-data bindings before rebuilding models; reloading one module is not
a sufficient export protocol.

**Seed preservation:** in ESPEI 0.9.1, `initialize_database` uses `setdefault`
for `GHSER` symbols and preserves existing SER rows and phase definitions.
`phase_fit` skips an existing unary `G` parameter. Thus even a fresh process can
retain old reference data from its supplied database. Missing SER metadata can
also fall back to SGTE91. Explicitly verify that the generated database contains
the intended plugin functions, unary references, and SER values. Changing JSON
and observing a successful generation call is not enough.

When a unary reference is inserted from the plugin, ESPEI scales the per-mole
reference expression by the number of non-vacancy atoms in the endmember formula.
Keep the native-parameter units and pycalphad site-ratio normalization consistent;
do not multiply all parameters by the total number of sites including vacancies.

## Current limitations to resolve incrementally

These are observed implementation issues, not instructions to silently modify
existing fits, dependencies, or phase definitions:

- Fitted magnetic `p` is not transferred. Changing a shared phase hint for one
  element can affect other unary and alloy descriptions; decide on a tested,
  endmember-safe treatment before implementation.
- Magnetic coefficient placement now matches installed pycalphad 0.11.2; the
  native branch jumps, ground-state reference difference, and gas-constant
  convention still require explicit review as described above. Historical fits
  made with the old formula are not automatically revalidated.
- Native two-state Cp remains active above `T_melt`, whereas the Cp fitter
  replaces non-lattice/non-magnetic solid contributions there. A correction must
  also preserve the intended G/S boundary matching.
- The fitter uses `R=8.314472`; pycalphad 0.11.2 uses `R=8.3145`. Set and test the
  numerical convention rather than silently changing existing fitted curves.
- The plugin relies on the Gibbs builder in librecalphad, so changing that code
  can change generated references even if the JSON is unchanged. Record both
  repository revisions and the ESPEI/pycalphad versions with validation results.
- The BCC `FE-fit-bcc.py` fits/saves candidates only; see the
  [candidate-fit guide](candidate-fitting.md#bcc-fe-driver). Use the separate
  [trial workflow](thermochemical-trials.md) for supported disposable exports.
  Neither a candidate bundle nor a disposable export constitutes scientific
  acceptance or authorizes live promotion.

## Installation and read-only discovery check

Use the same Python environment for librecalphad, ESPEI, pycalphad, and the plugin.
The companion's current `setup.py` declares a single `refstate.py` module but no
JSON resource packaging. An editable checkout is the supported development
workflow; do not assume a non-editable wheel includes the JSON files.

```sh
python -m pip install -e /path/to/librecalphad-refstates
```

In a fresh process, this check discovers the installed plugin and verifies ESPEI's
dictionary bindings without changing either repository or generating a database:

```python
from importlib.metadata import entry_points
import espei.refdata

plugins = [ep for ep in entry_points(group="espei.reference_states")
           if ep.name == "LCRefState"]
assert len(plugins) == 1, "Expected exactly one LCRefState plugin"
plugin = plugins[0].load()
for name in ("LCRefState", "LCRefStateStable", "LCRefStateSER"):
    assert getattr(espei.refdata, name) is getattr(plugin, name)
print("Plugin source:", plugin.__file__)
print("Stable elements:", sorted(plugin.LCRefStateStable))
print("Unary phases:", sorted(plugin.LCRefState))
```

Verify the printed source is the intended checkout. This is only a discovery
check: it does not establish Cp agreement, complete registry coverage, suitable
SER conventions, or fit acceptance.
