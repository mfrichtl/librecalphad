# Gibbs expression helpers

`libreCalphad.models.energy` builds mathematical contributions from caller-supplied
models. It does not install them into a database. The `librecalphad-databases`
repository owns the broader unary reference-state export guide, registry/native
split, and validation workflow. The LCRefState plugin still imports
`create_espei_custom_refstate_stable` from this package.

The builder uses `pycalphad.variables.R` for model-derived terms such as
weighted and acoustic Einstein. It does not rescale caller-supplied
symbolic Cp coefficients or affine offsets. Regenerating a registry model
with current tools can differ from an expression generated with an older
gas constant; use the recorded revision for historical replay.

## Debye quadrature

Supply the reviewed `{"debye_quadrature": {"theta": [420., "fix"], "order": 6}}`
block to `create_espei_custom_refstate_stable`. A positive scalar registry
`theta` is also accepted. The [Cp rule](candidate-fitting.md#debye-quadrature)
defines the same fixed nodes and weights for all temperatures:

$$
G_{\rm lat}=3RT\sum_i w_i\ln(1-\exp(-x_i\Theta_D/T)).
$$

This is J/mol atoms for positive T below 10000 K, using pycalphad's R.
No lattice zero-point term is included. Compare exact Debye G/H after
subtracting its 9RΘD/8 zero point, or explicitly reconcile the reference.
The lattice G/H/S/Cp limits are zero at 0 K; probe positive temperatures
after XML reload rather than substituting zero into the logarithms.
Total entropy still depends on offsets and other terms. No native `THETA`
may remain on the target. This parameterization does not change the
restrictions of `weighted_einstein` or permit export of numerical `debye`.

## Monatomic partition-function reference

The `monatomic_partition` recipe accepts aligned `theta_K` (strictly increasing
level temperatures starting at zero) and `degeneracy` (positive integers), plus
positive `T_ref_K`. Its only optional companion block is `offset`, with named
`HM` and `SM` coefficient sequences. It returns per-mole-of-atoms Gibbs energy:

```text
Z(T) = sum_i g_i exp(-theta_i/T)
G(T) = (5R/2) T [1 - ln(T/T_ref)] - RT ln Z(T) + delta_H - T delta_S
```

Here `theta_i`, `T`, and `T_ref` are in K; `g_i` is dimensionless; `delta_H` is
J/mol and `delta_S` is J/(mol·K). Use positive temperatures; the technical
LCRefState XML window [0, 10000 K) does not establish validity outside the
assessment's reviewed range. The builder uses fixed inputs, fits nothing,
assigns no standard pressure, and adds no pressure dependence, native terms,
or clusters. The assessment must declare the reference convention of its offsets.

## Named symbolic Cp-to-Gibbs binding

`create_espei_custom_refstate_stable` passes symbolic Cp coefficients by name to
`energy._symbolic_gibbs`, rather than constructing positional vectors. String,
SymPy, and SymEngine Cp expressions are supported, including constants with no
`T`. The builder reads the first scalar value of each expression-named coefficient
sequence (`[value]` and the existing fit/fix instruction lists remain supported).
It does not use optimizer indices, `symbols`, `variable_values`, or unrelated
metadata as thermodynamic values. Missing/malformed required coefficients and
nonfinite values are rejected; a free `P` is unsupported because the interface
does not accept pressure. Symbolic models need explicit `temp_bounds` outside
the Chen–Sundman recipe, which defaults to the unbounded positive-T solid interval.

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

## Chen–Sundman Gibbs export

Use the [constrained melt recipe](candidate-fitting.md#chen-sundman-solid-continuation)
and its fixed named solid coefficients. The builder verifies the continuation
coefficients or derives them from a complete fixed recipe. It integrates the
replaceable symbolic solid Cp and uses the following replacement above the
join:

$$
G_{\mathrm{upper}}(T)=H'-TS'+AT[1-\ln(T/1\,\mathrm{K})]
-\frac{BT_m^6}{30}T^{-5}-\frac{CT_m^{12}}{132}T^{-11}.
$$

Here \(T,T_m\) are in K; \(A,B,C\) are the normalized heat-capacity
coefficients in J/(mol·K). \(H'\), in J/mol, and \(S'\), in J/(mol·K),
include any supplied affine offset and are derived by matching \(G\) and
\(dG/dT\) at \(T_m\). This also matches \(H\) and \(S\) without adding
latent heat. The upper interval includes the exact join, as it does after
XML reload. The finite anchor must be below the native 10000 K window.
The builder rejects symbolic interval boundaries strictly inside the solid
branch: their exact Cp masks would otherwise change in XML.

The registry expression retains `debye_quadrature` on both sides of the
join, outside the affine matching calculation. It omits native `einstein`,
Xiong, and two-state energies.
Use the matching native parameters (`THETA`, `BMAGN` with `TC` or `NT`,
and `GD`) with appropriate phase hints and the same molar basis. A detached
registry that stores the entire two-state Gibbs difference only as native
`GD` can supply `melt.native_GD_Cp_at_T_high: [value, "fix"]` with the frozen
`A/B/C` and no `two-state` block. This scalar permits the registry builder
to recheck the anchor; it does not contribute to Gibbs energy. It is not a
fit or standalone Cp prediction input. Verify the full native and reloaded
models at the join and anchor with the actual database basis.
