# Endmember export audits: user guide

Use the audit tool to answer: **did the selected fitted values reach the stored
registry, loaded reference dictionaries, and direct native seed records as
intended?** It only checks the scope you declare. It does not refit, change
registries/SER metadata or database parameters, reload plugins, generate
databases, calibrate offsets, or establish Cp/G/H/S parity or assessment approval.

This is the maintained walkthrough for the reusable audit tool. The accompanying
[audit_export.example.json](audit_export.example.json) uses unary FE as an
illustration, not as a restriction of the library. The current command-line
wrapper is FE-specific and remains in the FE validation folder; general and
compound-endmember callers use the library runner described below. Moving the
example here does not make that wrapper a general-purpose CLI.

For exact API/schema details, see the
[audit architecture and plan reference](../../../docs/endmember-export-audit.md).
For LCRefState parameter ownership and reference conventions, see the
[unary export guide](../../../docs/unary-reference-state-export.md).
Its [symbolic binding contract](../../../docs/unary-reference-state-export.md#named-symbolic-cp-to-gibbs-binding)
explains how named values reach Gibbs expressions without relying on cached
vectors; a matching runtime expression alone does not establish thermodynamic parity.

## 1. Try the example without live assessment inputs

Use a source checkout with libreCalphad and its configured dependencies installed.
From the repository root, replace the output placeholder with a **new, writable
directory**, preferably in a separate local results workspace:

```sh
python libreCalphad/databases/LC-steels_validation/FE/audit_export.py \
  --config libreCalphad/examples/endmember_export_audit/audit_export.example.json \
  --output-dir /path/to/audit-results/example-run
```

The example deliberately has three `null` input paths. Expect a new `audit.json`,
an `incomplete` summary, and exit code **1**: its declared comparisons remain
`not_checked`. This is a successful demonstration of missing-input reporting,
not a failed installation and not an audit of the repository's current FE data.
Rerunning requires a different output directory; existing reports are not replaced.

Do not commit generated reports unless explicitly requested. The example JSON is
a source template, not a generated result or a vetted live assessment plan.

Use this example as the starting point for a new explicit plan. The former
assessment-specific BCC draft used shared legacy fit artifacts and is retired;
see the [FE-specific notes](../../databases/LC-steels_validation/FE/README.md#read-only-export-audit-driver)
for candidate-input limitations.

## 2. Prepare your own explicit plan

Copy the example into a separate audit workspace and edit the copy. Before a live
run, review the seed, phase scope, exact ordered constituent arrays, mappings,
parameter bounds, and raw normalization bases. Replace `EXAMPLE` declarations
with reviewed conventions; the tool does not verify a convention merely because
it has been written into the plan.

### Select inputs and targets

| Plan field | What to supply |
|---|---|
| `inputs.fitted_parameters` | The reviewed fitted-model JSON artifact, not fitting settings or optimizer diagnostics by assumption. |
| `inputs.registry` | The stored registry JSON to compare, not an automatically discovered companion checkout. |
| `inputs.seed` | The exact seed TDB/XML file you want to inspect, not an automatically selected generated database. |
| `targets[].id` | A unique local name used by the checks. |
| `targets[].phase` / `constituent_array` | Exact phase and ordered endmember, including vacancies and species labels. |
| `targets[].fit_path` | Dictionary keys selecting that endmember's model dictionary in the fitted artifact. |

Input paths resolve **relative to the plan file**, regardless of working
directory. A `null` path means unavailable; an explicitly named missing file is
an error. For example, `fit_path: ["FE", "BCC_A2"]` selects the combined FE fit
artifact's nesting, while `["BCC_A2"]` selects the fit-only command's output.
An empty path selects the whole supplied fitted dictionary. No nesting is guessed.

Sublattice order matters: AL:NI and NI:AL are different targets. Compound targets
do not inherit FE site ratios or molar conventions. Native checks compare raw
parameters, record seed site ratios, and apply **no automatic scaling**.

### Infinite source temperature bounds

Fit and registry artifacts may use numeric `Infinity` or `-Infinity` at the
endpoints of a two-item `temp_bounds` list, such as `[0, Infinity]`. These are
accepted source-file extensions for unbounded intervals, including in unselected
phases; you do **not** need a BCC-only snapshot or an arbitrary finite cutoff.
The loader preserves the numbers for model builders and hashes the original
file bytes. `NaN`, infinite coefficients, and other nonfinite metadata are still
rejected. Plans (including native `temperature_bounds`) remain strict finite JSON.

The example's `registry.symbolic_LT.temp_bounds` check shows the required
`value_kind: "literal"`. Numeric infinite endpoints compare exactly by sign;
they do not match the string `"Infinity"` or a report tag. Reports remain standard
JSON: an infinite endpoint is shown as
`{"kind": "nonfinite", "value": "Infinity"}` (or `"-Infinity"`), not a nonstandard
number. This is an explicit representation, not replacement of an infinite bound.
Runtime structural checks retain infinite relational endpoints and masks while
still rejecting infinite/NaN Gibbs values. Accepting a bound does not establish
the physical validity of the interval or provide thermodynamic parity.

### Declare each comparison

Each check supplies a stable `check_id`, target `id`, `kind`, and `options`.
Checks are not inferred from phases or model contents; extra unchecked values can
exist even in a passing report. The supported kinds are:

| Kind | Human-readable purpose |
|---|---|
| `registry_model` | Is the selected fitted model present as a stored parameter dictionary? This does not compare its coefficients. |
| `registry_parameter` | Does one named coefficient or explicit literal, such as expression text or temperature bounds, match? |
| `registry_alias` | Does the stored alias equal the expected symbol string? This does not resolve its expression. |
| `runtime_reference` | Does a supplied loaded reference equal the registry-derived expectation under the declared comparison convention? |
| `native_parameter` | Does one direct order-zero THETA, BMAGN, TC, NT, or GD seed entry match its named fitted expectation and declared window? |
| `native_magnetic_p` | Does named fitted magnetic p equal the selected phase-wide hint? |
| `native_phase_hint` | Does a separately declared activation or other phase-wide hint match? |
| `not_checked` | Keep a future comparison explicitly in scope without pretending it has run. The example uses this for Cp. |

Options must match the [plan reference](../../../docs/endmember-export-audit.md#explicit-plan-runner-and-file-reports).
In particular, supply registry/runtime keys explicitly, declare native
`temperature_bounds` and `normalization_basis`, and keep plugin and consumer
bindings as separate checks. Native windows are `[lower, upper)`, zero elsewhere.
TC and NT may coexist; forbid a type only when your assessment requires its absence.
THETA stores `ln(theta)`, not theta itself; GD is a two-state Gibbs-energy
difference, not an enthalpy difference. Registry and native channels must both be
checked: agreement in one channel cannot establish a complete export.

### Comparison conventions: meaningful differences versus representation

Native parameter checks default to `"comparison": "representation_normalized"`;
runtime checks can explicitly select the same convention, as the example does.
It accepts equal numeric values stored as integers or floats (`10000` versus
`10000.0`), reordered `And`/`Or` conditions and commutative sums/products, and
equivalent relational directions (`T >= 0` versus `0 <= T`). It does not reorder
**Piecewise branches**: their priority can change the function. Inequality
strictness, endpoints, fallback values, symbol assumptions, and noncommutative
operand order remain significant.

Normalized expression comparisons use **`relative_tolerance: 1e-8` by default**,
with **no absolute tolerance**. Corresponding numeric values match when
`abs(a - b) <= relative_tolerance * max(abs(a), abs(b))`. This symmetric rule
accepts small XML coefficient-rounding differences; it does not round the input
values or rewrite their expressions. Zero versus a nonzero value still fails at
the default tolerance, however small the nonzero value is.

Set `"relative_tolerance": 0` on a native/runtime check for exact normalized
numeric values, or supply another finite nonnegative relative tolerance.
Conditions (including all interval bounds), exponents, and unconditional fallback
values remain exact; branch priority and symbol assumptions are never relaxed.
Commutative operands are matched one-to-one rather than greedily by numeric order.
There is no algebraic simplification, reference-symbol resolution, or sampled
thermodynamic comparison. Registry coefficient/literal checks retain their
existing exact-value rules; phase-hint checks and expression text remain exact too.

For representation-sensitive diagnostics, select `"comparison":
"symbolic_structure"` explicitly. Runtime `"exact_text"` remains available too.
Those modes always use zero effective tolerance, regardless of the numeric option.
Reports preserve original `text`/`structure` snapshots and record the convention
and effective `relative_tolerance`/`absolute_tolerance`, plus
`raw_structure_equal` when both expressions were compared. A normalized
pass can therefore show different original structures without hiding the inputs.
Existing runtime plans selecting `symbolic_structure` remain strict until edited;
native plans omitting `comparison` use the new normalized default.

For native GD, the FE wrapper offers the opt-in `"parser": "trusted_sympy"`.
Use it **only for trusted fitted expression text**, never untrusted files.
The native adapter substitutes named coefficients, not cached optimizer vectors.
Missing coefficients cannot be repaired by `symbols` or `variable_values` caches.

## 3. Run the configured audit

Use the command above with `--config` pointing to your edited plan and a new
`--output-dir`. The output path follows the caller's working directory when
relative. It must be separate from input/configuration directories and receives
only `audit.json`. Input files and existing reports are never overwritten.

### Supply already-loaded runtime dictionaries through Python

The CLI never discovers, imports, or reloads the reference-state plugin or ESPEI.
Runtime checks therefore stay `not_checked` from the CLI. To inspect dictionaries
**already loaded in your calling process**, use the FE Python entry point from
the repository root:

```python
from pathlib import Path
import runpy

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

The illustrative variables must be supplied by your process. Labels must match
each check's `runtime_name`; they are not verified module identities. Passing a
freshly rebuilt expectation in place of the actual loaded dictionary would not
audit caching or consumer bindings. Do not reload the dictionaries you intend to
inspect merely to make a mismatch disappear.

The FE wrapper registers `LCRefState.models`, using the existing Gibbs builder,
and `LCRefState.alias_0_10000`, preserving the complete current alias mask.
Stable expressions and aliases need separate checks. Debye export safeguards
remain active; unsupported Debye contributions are not silently dropped.

### Use the reusable runner for other assessments

General/compound callers use
`libreCalphad.databases.endmember_audit_runner.run_endmember_audit_files`, passing
their plan, new output directory, already-loaded tables, and explicitly registered
builders/parsers. Its in-memory counterpart, `run_endmember_audit`, accepts loaded
fit, registry, and seed inputs without file I/O. Neither function infers FE keys
or imports callback names from the configuration. Supply assessment-appropriate
builders and normalization declarations; matching a compound registry entry does
not prove that the current LCRefState plugin supports its key format.

## 4. Read the report before using anything downstream

1. Check `scope`: are all intended targets and comparisons actually declared?
2. Read both `summary.status` and `summary.complete`. A failure can coexist with
   pending checks; completeness is not success, and success is not approval.
3. Review each finding's `message`, `code`, `expected`, `observed`, and `evidence`.
   Severity is separate from the outcome, not an acceptance policy.
4. Confirm `provenance`: input/configuration SHA-256 hashes, package/Python
   versions, declared plan, and supplied runtime-table labels. Editable-source
   changes may share a package version; record reviewed source revisions in the
   plan's optional `provenance` object. Do not put secrets or private paths there.

| Finding status | How to interpret it |
|---|---|
| `passed` | This declared comparison matched under its stated convention. |
| `failed` | A supported comparison disagreed, or an expected destination/required hint was missing or ambiguous. Investigate before promotion. |
| `not_checked` | Required inputs/expectations were unavailable or this was a planned placeholder. Nothing was established. |
| `unsupported` | The mapping, builder, expression, or contribution is not supported for this check. Do not treat it as a pass. |
| `not_applicable` | A supplied check explicitly does not apply. This is not a successful comparison. |

Exit code **0** means the declared scope passed. Code **1** covers failed,
incomplete, empty, or wholly not-applicable scopes. Code **2** covers argument,
configuration, and handled I/O errors; fix the error rather than interpreting it
as a scientific report. A zero exit code does not establish a complete export.

### Common findings and next actions

- **Missing input or runtime table:** supply the intended artifact/table or leave
  the check explicitly pending; do not fabricate a replacement result.
- **Missing/duplicate native entry:** inspect the exact target, seed, type, and
  order. The audit will not select, sum, remove, or rewrite ambiguous records.
- **Structural mismatch with similar printed expressions:** inspect `structure`
  evidence and `comparison` as well as text. Normalized comparisons accept equal
  integer/float values and condition ordering; strict structure comparisons do
  not. Normalized comparisons also accept corresponding numeric values within
  the declared relative tolerance, but retain exact masks and assumptions. A
  mismatch is not automatically a physics discrepancy.
- **Runtime mismatch:** investigate source selection, mappings, builders, and
  loaded/consumer bindings. The finding does not prove caching was the cause.
- **Magnetic hint mismatch:** do not change a phase-wide hint to accommodate one
  endmember without assessment review; other endmembers may be affected.
- **Unsupported Debye export:** retain the safeguard. A Debye theta is not a
  native Einstein THETA, even when numerical Debye fitting succeeded.

After transfer findings have been reviewed, thermodynamic parity and reference
conventions require separate validation. This tool does not choose H/S offsets,
authorize refitting, or promote any results.

## Keeping this walkthrough current

When check kinds/options, plan or report schemas, callbacks, CLI behavior, or
safety limitations change, update **this guide, the adjacent example plan, the
technical reference, and the relevant tests together**. The tests exercise the
relocated example through the real driver, check local documentation links, and
ensure supported check kinds are represented here. Keep generated reports out
of the examples directory; it contains maintained source guidance only.
