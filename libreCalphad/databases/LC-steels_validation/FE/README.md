# Fe heat-capacity fitting

From the repository root, with the package and ESPEI installed:

```sh
python libreCalphad/databases/LC-steels_validation/FE/fit_cpm.py \
  --datasets /path/to/ESPEI-datasets/datasets \
  --phase BCC_A2 \
  --output-dir /path/to/fit-results
```

Choose `BCC_A2`, `FCC_A1`, `LIQUID`, or `GAS`. The command reads the phase settings from `FE-params.json` (override with `--params`) and selects matching Fe CPM datasets. It writes a fitted-parameters JSON file and a comparison plot to the output directory. Review the fit before using its parameters in the ESPEI workflow; the command does not update the database or reference states.

## Combined BCC assessment script

`FE-fit-bcc.py` is a separate, combined workflow. Its `FE-params.json` input,
`_fitted_params.json` output, `_fit_diagnostics.json` output, and plots resolve
relative to the script directory, regardless of the working directory. The
dataset directory still comes from `system.datasets` in `run_param_gen.yaml`.

The script updates `FE.BCC_A2` in `_fitted_params.json`, preserving other entries.
It separately updates `FE.BCC_A2` in `_fit_diagnostics.json` with optimizer
success/status/message, iteration and evaluation counts, the optimizer parameter
vector, the dimensionless relative-residual objective, and dataset references.
Both files are written atomically **before plotting**, so a plotting failure does
not lose the fit or its diagnostics. Fits that exhaust the iteration limit are
still saved, and the existing downstream assessment behavior is unchanged.

After saving and plotting, this script continues to update external reference-state
files, regenerate databases, calculate properties, and adjust multi-phase offsets
in `FE-params.json`. It is **not** a fit-only command. The saved Cp fit is a snapshot
before those subsequent offset adjustments, not a final offset-calibrated assessment.

TODOs:
- Separate Cp fitting/persistence from the downstream assessment operations.
- Define acceptance criteria and an approval mechanism before promoting fitted
  results to assessment inputs or databases. Diagnostics currently record solver
  status; they do not constitute approval.

## Read-only export audit driver

`audit_export.py` joins stored-registry, supplied loaded-reference, and native
seed checks without running the combined assessment script. It does not fit,
update registries/SER metadata, alter seed parameters/hints, generate databases,
calibrate offsets, or validate thermodynamics.

Start by copying and editing `audit_export.example.json` into a separate audit
workspace. The example has **null input paths** and an illustrative BCC-only
scope; it is not a vetted live FE plan. Before auditing live inputs, confirm the
seed, phase scope, exact constituent arrays, mappings, parameter bounds, and raw
normalization bases. No defaults select the current assessment files.

```sh
python libreCalphad/databases/LC-steels_validation/FE/audit_export.py \
  --config /path/to/audit-workspace/plan.json \
  --output-dir /path/to/audit-results/new-run
```

Paths in `inputs` resolve relative to the plan, not the script or working
directory. `null` means unavailable and leaves dependent checks `not_checked`;
a named missing file is an error. The fitted input is a model artifact, not
`FE-params.json` by assumption: use explicit `fit_path` keys such as
`["FE", "BCC_A2"]` for `_fitted_params.json`, or `["BCC_A2"]` for the fit-only
command's output. No phase/model/parameter checks are invented from file contents.

The output directory must be **new** and separate from input/configuration
directories. It receives only `audit.json`; prior reports are never replaced.
Provenance records configuration/input SHA-256 hashes, package/Python versions,
the declared plan, and supplied runtime-table labels. Paths and timestamps are
not collected automatically. Put reviewed source revisions or additional runtime
provenance in the plan's optional `provenance` object; do not include secrets or
private paths. Reports are generated results and should not be committed without
explicit approval.

The CLI never loads/discovers/reloads the reference-state plugin or ESPEI.
Runtime checks therefore remain `not_checked` from the CLI. To check dictionaries
that are **already loaded** in a process, call the Python entry point explicitly:

```python
from pathlib import Path
import runpy

# Resolve this source script from the repository root; it is not a plugin import.
driver = runpy.run_path(str(Path(
    "libreCalphad/databases/LC-steels_validation/FE/audit_export.py"
)))
report = driver["audit_fe_export"](
    "/path/to/audit-workspace/plan.json",
    "/path/to/audit-results/new-runtime-run",
    runtime_tables={
        "plugin.stable": already_loaded_plugin_stable,
        "plugin.phase": already_loaded_plugin_phase,
        "consumer.stable": already_loaded_consumer_stable,
    },
)
```

The illustrative variables above must be supplied by your calling process. Table
labels must match each runtime check's `runtime_name`; they are not verified
module identities. Keep plugin and consumer bindings as separate checks. The
driver registers `LCRefState.models` (the existing Gibbs builder) and
`LCRefState.alias_0_10000` (the complete current alias mask), not a new unary Gibbs
implementation. Debye builder rejections remain `unsupported`.

For an explicitly planned native `GD` check, select `"parser": "trusted_sympy"`
only for trusted fitted expression text. This opts into SymPy parsing; do not use
it with untrusted files. Named coefficients are substituted by the native
adapter, never copied from cached vectors. No parser is chosen implicitly.

Exit codes: `0` means the declared scope passed; `1` means failed, incomplete,
empty, or wholly not-applicable scope; `2` means an argument/configuration or
handled I/O error. A zero exit code is **not** assessment approval. Native and
runtime structural checks retain exact representation rules, so rounding or
integer/float differences can be findings rather than evidence of a physics
error. Cp/G/H/S parity and reference conventions remain separate work.

See the [audit-plan schema](../../../../docs/endmember-export-audit.md#explicit-plan-runner-and-file-reports)
for check kinds and configuration fields. Reusable orchestration and I/O live in
`libreCalphad/databases/endmember_audit_runner.py`; FE choices stay in this driver.

## Models and fitting conventions

### Export through the reference-state plugin

Use the companion `librecalphad-refstates` ESPEI plugin for unary Gibbs reference
states, coordinated with native parameters in the seed database. For Fe, map the
reviewed BCC model to `FE`, keep `FE-BCC_A2: "GHSERFE"`, and map other reviewed
phase models to `FE-PHASE` entries in `LCRefstates.json`. The fit file's outer
`FE -> phase -> model` nesting is not the plugin registry format.

Follow the [unary export guide](../../../../docs/unary-reference-state-export.md)
before updating the registry or SER metadata. In particular, generate in a fresh
process and check for stale symbols/unary parameters in the seed database.
Current magnetic-parameter/formula and melt/two-state mismatches mean the existing
combined scripts must not be treated as a verified, complete export workflow.

To use numerical Debye fitting, supply a separate `--params` file with the phase's lattice entry replaced by `"debye": {"theta": [250, [200, 400], "fit"]}`. Use `[300, "fix"]` to hold theta fixed, or omit the bounds to use `(1e-6, 2500)` K. Select only one of `einstein`, `holzapfel`, and `debye`; theta and any custom lower bound must be positive. Debye fits can be plotted and saved as fitted-parameter JSON, but Gibbs reference-state generation and database parameter export are not implemented and explicitly reject these models. A Debye theta must not be substituted directly for pycalphad's Einstein theta.

Exact Debye Gibbs energy, enthalpy, and entropy are available numerically and as SymPy expressions through `libreCalphad.models.energy._debye_gibbs`, `_debye_enthalpy`, and `_debye_entropy`. These include zero-point energy `9R*theta/8` and use `S(0)=0`; enthalpy/entropy reference offsets must be added separately. Their integral expressions cannot be compiled by the current pycalphad/SymEngine backend, so these helpers do not enable database export. See the [energy expressions and usage](../../../../README.md#debye-gibbs-energy-enthalpy-and-entropy).

The fitting objective is the norm of the relative Cp residuals. An observed Cp of exactly zero is an exact constraint: a matching prediction contributes zero, while a nonzero prediction receives an infinite objective. Nonfinite observed or predicted values also receive an infinite objective rather than being ignored. No epsilon or weighting floor is added, so the relative residuals for nonzero observations are unchanged. Experimental values rounded to zero should not be treated as exact zero-Cp constraints.

For a phase with a `melt` model, the selected lattice (Einstein, Holzapfel, or numerical Debye) and magnetic contributions remain active above `T_melt`; the other solid contributions are replaced by the melt correction. When `liquid_Cp` is specified, the fit fixes the melt expression's `a` parameter to `liquid_Cp - 3R` when a lattice contribution is present, so the total heat capacity approaches `liquid_Cp`.

The generated custom Gibbs reference state retains pycalphad's Einstein and Xiong solid contributions above `T_melt` and matches Gibbs energy and entropy at the boundary.

The Xiong magnetic heat capacity follows `Cp = -T * d²G/dT²` for the Gibbs energy in equations (12)–(14) of Xiong et al. (2012), doi:10.1016/j.calphad.2012.07.002. Earlier versions included an extra `T/Tcrit` multiplier in the magnetic heat capacity. Fits made with that expression should be repeated against the experimental CPM datasets and reviewed before updating database parameters; existing fitted parameters and databases are not automatically changed.
