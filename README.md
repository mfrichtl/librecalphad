# About
Welcome to the LibreCalphad project. The purpose is to create a set of open CALPHAD databases and property models for use with open-source modeling software, such as [pycalphad](https://pycalphad.org/docs/latest/#). It is currently (and probably always will be) a work in progress. User discretion is advised. I make no assertions as to the accuracy of the results and highly recommend you validate them versus other CALPHAD software or reliable references.  If you want to help make this software better, please do. See the contributing section below for more information.

# Steel Database
- The steel database file (mf-steel.tdb) is decent, but there are too many opportunities for improvement to list. Known errors are documented in the frontmatter, though other issues probably exist.
- The mobility and molar volume databases (mf-mobility.tdb and mf-volume.tdb) are designed to be used in conjunction with mf-steel.tdb. Therefore, things like phase definitions are not contained in these support databases, which will likely cause errors if you try to use them standalone.

The rest of the files don't really do much for now. More will be added to this at a later date.

# Property Models
A martensite-start temperature model for steels is currently available. It still needs much work, but is a good start for collaboration. See the README in it's folder or the notebook in the examples folder for more information.

# Heat-capacity fitting

Numerical Debye fitting is available through the standard Cp fitting interface:

```python
from libreCalphad.models.heat_capacity import fit_heat_capacity
from libreCalphad.plotting import plot_heat_capacity_from_models

models = {"debye": {"theta": [250, [200, 400], "fit"]}}
fits, fitted_models = fit_heat_capacity(cpm_datasets, models)
fig, ax = plot_heat_capacity_from_models(fitted_models, cpm_datasets)
```

Here `cpm_datasets` is a list of ESPEI CPM datasets. Fitting also accepts a DataFrame
with `temperature`, `Cp`, and `reference` columns. Debye temperatures are in kelvin:
use `[300, "fix"]` for a fixed value or `[250, "fit"]` for default bounds
`(1e-6, 2500)`. Custom bounds must be positive, ordered, and contain the initial
value. Select only one lattice model: `einstein`, `holzapfel`, or `debye`.

Numerical Debye supports Cp fitting and plotting, plus the exact energy functions
below, but **not pycalphad Gibbs reference-state or database export**. Those export
functions reject Debye models explicitly. For the existing pycalphad export
workflow, fit an Einstein model separately rather than reusing a Debye temperature
as an Einstein temperature. See the
[Fe fitting workflow](libreCalphad/databases/LC-steels_validation/FE/README.md) for
experimental-data selection and output review.

## Candidate-fit results

The `libreCalphad.fitting` result contract separates named coefficients,
optimizer diagnostics, and finite-value checks from scientific acceptance.
It retains unsuccessful/invalid candidates without approving them for export.
`fit_heat_capacity_candidate` wraps the existing Cp fitter on caller-selected data,
returning those candidates without writing or exporting results. See the
[candidate-fit guide](docs/candidate-fitting.md) for types, outcome rules, adapter
provenance, and synthetic examples. `save_candidate` explicitly writes a new review
directory containing strict-JSON evidence, goodness-of-fit diagnostics, residuals,
plots, and both Markdown and standalone HTML reports. Experimental observations
and synthetic targets are summarized separately. Saved candidates remain unapproved. The
[BCC Fe driver](libreCalphad/databases/LC-steels_validation/FE/README.md#bcc-candidate-fit-driver)
now uses this fit-only workflow with explicit input/output paths. Its former
combined workflow is archived separately; the other combined FE scripts remain
unchanged.

The [candidate retention policy](docs/candidate-fitting.md#candidate-artifact-retention)
keeps three Cp and three Gibbs candidates per target during fitting, reducing to
one selected compatible pair on explicit promotion, with required dependencies protected.

For paired unscaled/scaled Nelder–Mead and scaled TRF comparisons on explicit
models and data, see the [controlled Cp benchmark guide](docs/heat-capacity-benchmarks.md).
Benchmarks retain diagnostics without changing defaults or accepting fits.
Symbolic Cp fitting, candidate predictions, and plotting use named coefficients,
not expression/key ordering or cached vectors; see the
[binding contract](docs/candidate-fitting.md#symbolic-cp-coefficient-binding).

## Unary reference-state export

Fitted unary endmembers are exported through the companion
[librecalphad-refstates](https://github.com/mfrichtl/librecalphad-refstates) ESPEI
plugin, together with native pycalphad parameters in the input database. See the
[unary export guide](docs/unary-reference-state-export.md) for registry key
mapping, parameter ownership, SER conventions, import/seed refresh requirements,
and the current Cp-export limitations. A saved fit or a loaded plugin alone is
not a validated database export.
Symbolic Cp-to-Gibbs integration and reference-state assembly also use named
coefficients; see the
[binding and reference conventions](docs/unary-reference-state-export.md#named-symbolic-cp-to-gibbs-binding).

## Endmember export audit reports

The reusable `audit_endmember_export` API represents unary and compound
endmembers by phase and sublattice configuration. It assembles structured reports
from an explicit check plan and supplied findings. Separate read-only adapters
compare selected fitted models, named coefficients/literals, and explicit symbol
aliases against a supplied stored registry, then registry-derived expectations
against supplied loaded reference dictionaries. Native seed adapters also compare
direct `THETA`, magnetic, and `GD` records and explicitly selected phase hints.
Mappings, bounds, builders/parsers, and normalization bases are explicit. These
checks do not load/reload plugins, modify assessment files, generate databases,
or validate thermodynamics. See the
[audit report architecture](docs/endmember-export-audit.md) for the API, status
semantics, strict JSON output, and planned comparison adapters.
The [audit user guide and example](libreCalphad/examples/endmember_export_audit/README.md)
explain setup, explicit plans, CLI/Python usage, report interpretation, and current
limitations. The FE walkthrough uses no live assessment defaults; reusable
orchestration also supports explicitly configured compound endmembers.

## Debye Gibbs energy, enthalpy, and entropy

For a constant Debye temperature, define $y=\theta_D/T$ and

$$D_3(y)=\frac{3}{y^3}\int_0^y\frac{x^3}{e^x-1}\,dx.$$

The corresponding molar lattice energies are

$$G_D=\frac{9}{8}R\theta_D+RT\left[3\ln(1-e^{-y})-D_3(y)\right],$$
$$H_D=\frac{9}{8}R\theta_D+3RTD_3(y),\qquad
S_D=R\left[4D_3(y)-3\ln(1-e^{-y})\right].$$

These satisfy $G_D=H_D-TS_D$ and $C_p=-T\,d^2G_D/dT^2$ for the same fixed-theta
lattice model used by `_debye_Cp`. No thermal-expansion or separate $C_p-C_v$
correction is included. The convention includes zero-point energy
$H_D(0)=G_D(0)=9R\theta_D/8$ and $S_D(0)=0$; add $H_0-TS_0$ to Gibbs energy for
other enthalpy/entropy reference offsets.

```python
from libreCalphad.models import energy

gibbs = energy._debye_gibbs([0, 300, 1500], theta=300)  # J/mol
enthalpy = energy._debye_enthalpy([0, 300, 1500], theta=300)  # J/mol
entropy = energy._debye_entropy([0, 300, 1500], theta=300)  # J/mol/K
gibbs_expression = energy._debye_gibbs(None, theta=300, ret_expr=True)
```

Numeric evaluation uses quadrature of the exact Debye integral. All three helpers
accept scalars or temperature arrays (finite and nonnegative), with positive finite
theta. `ret_expr=True` ignores the temperature argument and returns an exact SymPy
expression in `T`, with the zero-temperature limit handled explicitly; symbolic
positive theta is also supported. These integral expressions can be differentiated
and evaluated in SymPy, but cannot be compiled by the current pycalphad/SymEngine
LLVM backend. The export safeguards therefore remain in place.

## Magnetic energy reference

The standalone `_xiong_gibbs`, `_xiong_entropy`, and `_xiong_enthalpy` helpers in
`libreCalphad.models.energy` use the magnetic ground state as their reference:
the magnetic contributions satisfy `G(0) = H(0) = S(0) = 0`. They convert the
ordering energy in [Xiong et al. (2012), equations (12)–(14)](https://doi.org/10.1016/j.calphad.2012.07.002)
using `G_ground(T) = G_Xiong(T) - G_Xiong(0) - T*G_Xiong'(0)`.

With `F` denoting the appropriate `_g_int` series, Gibbs energy is
`-R*T*log(beta+1)*F/D` below and at `Tc`. Only the branch above `Tc` adds the
disordering term `-R*log(beta+1)*(T - 0.38438376*Tc/(p*D))`. Entropy is calculated
from the full derivative `S = -dG/dT`, and enthalpy from `H = G + T*S`. Numerical
and symbolic Gibbs evaluation use the same gas constant. For symbolic Gibbs,
`ret_expr=True` returns the expression for the branch selected by `T_arr`, not
a complete piecewise expression.

This corrects the previous low-temperature Gibbs offset and constant entropy;
it does not change the magnetic Cp expression or existing fitted parameters.
Published rounded coefficients leave very small residual mismatches at `Tc`
(about `1.1e-4` J/mol in G and `1.6e-9` J/mol/K in S for beta=2, p=0.37,
Tc=1000 K). The standalone ground-state reference must not be added to pycalphad's
built-in magnetic contribution without accounting for its different reference.
No database or exported reference-state changes are made by these helpers.

## Two-state heat capacity and energies

The `two-state` Cp model treats its `expression` as the Gibbs difference
`delta_G(T)` between states of equal degeneracy. The excited-state fraction is
`chi = exp(-delta_G/(R*T)) / (1 + exp(-delta_G/(R*T)))`; the same dimensionless
argument is used in both exponentials. The resulting Cp is consistent with
`-T*d²G/dT²` for `G = -R*T*log(1 + exp(-delta_G/(R*T)))`.

Earlier versions incorrectly used `-delta_G*T/R` in the population denominator.
This affects Cp when `delta_G - T*d(delta_G)/dT` is temperature-dependent, including
expressions with `T*log(T)` terms. Fits made with that implementation should be
repeated against experimental CPM data and reviewed before downstream use.
Existing fitted parameters and thermodynamic databases are not updated automatically.

The corresponding `libreCalphad.models.energy._twostate_gibbs` helper accepts a
Gibbs-difference expression as a string or symbolic expression. Numerical evaluation
accepts scalar or array temperatures. Set `ret_expr=True` to return a symbolic
expression regardless of the temperature argument; both paths use the same gas
constant. With `symbols=None` (the default), no parameter substitutions are made.
For a parameterized expression, list the names in `symbols` and supply parameter
sequences in the same format used by the Cp helper:

```python
from libreCalphad.models import energy

gibbs_expression = energy._twostate_gibbs(
    None, expression="a + b*T + c*T*log(T)",
    symbols=["a", "b", "c"], ret_expr=True,
    a=[15000, "fix"], b=[-5, "fix"], c=[-1, "fix"],
)
```

Missing requested parameters and empty parameter sequences raise `ValueError`.
Unsubstituted parameters may remain in symbolic results, but numerical evaluation
requires all parameters except temperature to be resolved.

The `_twostate_entropy(T_arr, dE, coef_list, ret_expr=False)` and
`_twostate_enthalpy(T_arr, dE, coef_list, ret_expr=False)` helpers derive
`S = -dG/dT` and `H = G + T*S` from that same Gibbs expression. Here `dE` means
the Gibbs difference `delta_G(T)`, not a temperature-independent enthalpy gap.
For `delta_H = delta_G - T*d(delta_G)/dT`, the results are
`H = chi*delta_H` and `S = R*log(1 + exp(-delta_G/(R*T))) + chi*delta_H/T`.
This includes derivatives of temperature-dependent gaps.

These helpers retain their positional arguments. For a number, string, or symbolic
`dE`, pass `coef_list=[]`. A list of terms instead means
`delta_G = sum(dE[i]*coef_list[i])`, with one coefficient per term in both numerical
and symbolic modes. Include temperature explicitly in those terms or coefficients;
the symbolic path no longer silently replaces coefficients with powers of `T`.
Numerical evaluation accepts positive scalar or array temperatures and preserves
array shape; `ret_expr=True` ignores the temperature argument.

```python
entropy = energy._twostate_entropy(1000, "15000 - 5*T - T*log(T)", [])
enthalpy_expression = energy._twostate_enthalpy(
    None, "15000 - 5*T - T*log(T)", [], ret_expr=True,
)
```

This corrects the previous entropy population-term sign and the enthalpy helper's
omission of `G` from `H = G + T*S`, as well as its broken array evaluation. No
fitted parameters or database reference states are changed.

# Contributing
Do you want to help improve this software? Great! Unsolicited pull requests are gladly appreciated! If you find an issue with a system, but do not know how to help fix it, open an issue and provide as much information as you can. Images of current behavior and references to expected behavior will help tremendously. Please check that this particular issue isn't documented elsewhere.

To install the package and run its Python tests locally (Python 3.11–3.13):

```sh
python -m pip install '.[test]'
python -m pytest -q libreCalphad/tests
```

NumPy is constrained to `<2.5` because pycalphad 0.11.2 assigns directly to array
shapes, which emits deprecation warnings with NumPy 2.5. This keeps the plotting
regression tests' warnings-as-errors checks intact until pycalphad supports the
newer API. To apply this constraint to an existing environment, run
`python -m pip install 'numpy<2.5'` before running the tests.
