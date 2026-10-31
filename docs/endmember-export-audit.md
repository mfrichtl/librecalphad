# Endmember export audit report architecture

The reporting API lives in `libreCalphad/databases/endmember_audit.py`:

```text
audit_endmember_export(planned_checks, findings=(), *, provenance=None) -> dict
```

**The report builder assembles supplied findings; it does not run comparisons.**
Read-only adapters in `libreCalphad/databases/endmember_registry_audit.py` now
compare selected fitted-model values with a caller-supplied stored registry.
`libreCalphad/databases/endmember_runtime_audit.py` compares registry-derived
expectations with supplied loaded reference dictionaries. These modules do not
read assessment files, import/reload plugins or ESPEI/pycalphad, write results,
or make fit-acceptance/promotion decisions.
`libreCalphad/databases/endmember_native_audit.py` additionally reads supplied
seed databases to compare direct native parameter records and phase-wide hints.
Effective pycalphad Model contributions and thermodynamic comparisons are not
implemented. File loading, serialization to files, and command-line presentation
remain separate work.

FE unary endmembers are the first intended scientific test case, not an
architectural restriction. Compound endmembers use the same report contract.
The existing [unary reference-state workflow](unary-reference-state-export.md)
describes the specific LCRefState mapping that a caller can supply explicitly;
its unary key convention is not imposed on all endmember reports.

## Identities and findings

- `EndmemberTarget(phase, constituent_array)` identifies an endmember using its
  phase and ordered sublattices. `(("FE",), ("VA",))` and `(("AL",), ("NI",))`
  are supported, as are opaque compound-species labels. Each sublattice must
  contain exactly one species; mixed site occupancy is not an endmember.
- Sublattice order matters: `AL:NI` and `NI:AL` in the same phase are distinct.
  Species names and vacancies are preserved, not interpreted or uppercased.
  List-based configurations are copied into tuples for a stable identity.
- `AuditCheck(check_id, target)` declares a check in the report scope. Check IDs
  should be stable machine-readable names, e.g. `native.THETA`. The same ID may
  appear for different targets, but each ID/target pair must be unique.
- `AuditFinding(check, code, status, message, ...)` supplies one result for a
  declared check. It includes severity, optional model/parameter labels,
  expected/observed values, and evidence. Use stable issue codes and descriptive
  messages rather than requiring downstream tools to parse prose.

There is currently one finding per planned check. Plan parameter-level checks
when separate results are needed for multiple parameters. Undeclared findings
and duplicate results raise errors rather than silently extending scope or
discarding evidence. Output follows plan order, not finding arrival order.

Reference phases, site ratios, species compositions, normalization, plugin names,
and paths are not guessed. Comparisons must receive the relevant data
explicitly; their reference/normalization basis can be recorded in evidence.

## Outcome is not approval

| Finding status | Meaning |
|---|---|
| `passed` | The supplied check result satisfied its comparison. |
| `failed` | The supplied check result did not satisfy its comparison. |
| `not_checked` | No result is available; the comparison has not established an outcome. |
| `unsupported` | The declared check cannot currently be performed by its adapter. |
| `not_applicable` | The check explicitly does not apply to this target; explain why in its message. |

Severity is separately `info`, `warning`, or `error`; it does not override a
finding's outcome or implement an acceptance threshold. Every finding requires a
nonempty message. The API inserts `AUDIT_CHECK_NOT_RUN`/`not_checked` findings for
planned checks without supplied results.

The report summary has independent status and completeness:

- An empty plan is `not_checked` and incomplete, never a pass.
- Any failed check makes the summary `failed`, even if other checks are pending.
- A nonempty plan is complete only if it contains no `not_checked` or
  `unsupported` outcomes. A complete report can still fail.
- Without failures, pending/unsupported checks produce `incomplete`.
- A complete plan containing only `not_applicable` outcomes is
  `not_applicable`, not a pass.
- Otherwise a complete plan with passed checks is `passed`.

`passed` means only that the **declared checks** passed. It does not establish
that every necessary check was declared, that a model is physically adequate,
or that a fit/database has been approved. No `approved` field is generated.

## Example: record results without assuming a unary target

```python
from libreCalphad.databases.endmember_audit import (
    AuditCheck, AuditFinding, EndmemberTarget, audit_endmember_export,
)

target = EndmemberTarget("B2", (("AL",), ("NI",)))
coefficient_check = AuditCheck("model.coefficient", target)
database_check = AuditCheck("database.reference", target)

# Illustrative evidence from a caller, not a comparison performed by this API.
finding = AuditFinding(
    check=coefficient_check,
    code="COEFFICIENT_MATCH",
    status="passed",
    message="The supplied coefficient values agree.",
    model="example",
    parameter="a",
    expected=1000.0,
    observed=1000.0,
    evidence={"comparison_basis": "example only"},
)
report = audit_endmember_export(
    [coefficient_check, database_check],
    [finding],
    provenance={"input_hashes": {"fit": "example-content-hash"}},
)
assert report["schema_version"] == "1.0"
assert report["summary"]["status"] == "incomplete"
assert report["summary"]["counts"]["passed"] == 1
assert report["summary"]["counts"]["not_checked"] == 1
assert report["findings"][1]["code"] == "AUDIT_CHECK_NOT_RUN"
```

## Read-only stored-registry adapters

All three functions return one `AuditFinding` for a caller-declared `AuditCheck`:

| Function | Comparison |
|---|---|
| `compare_registry_model(check, fitted_models, registry, *, registry_key, model)` | Checks that the requested fitted model and stored model are parameter dictionaries. Presence only, not coefficient agreement or export support. |
| `compare_registry_parameter(check, fitted_models, registry, *, registry_key, model, parameter, value_kind="coefficient")` | Compares one named coefficient or explicit literal value. |
| `compare_registry_alias(check, registry, *, registry_key, expected_alias)` | Compares the stored entry with the supplied symbol string. Does not resolve or validate the symbol's expression. |

Select the fitted endmember dictionary **before** calling these functions. For
example, select `artifact["FE"]["BCC_A2"]` in a unary driver; do not pass the
outer artifact. `registry` is the already-loaded registry mapping. Registry keys
are explicit and opaque: bare element keys, phase keys, and compound keys are
never constructed or validated against the target by the adapter. The caller is
responsible for selecting the right fit and mapping it to the right target/key.
This API does not establish that the current LCRefState plugin supports a
compound key merely because its contents match.

- `registry_key=None` yields `REGISTRY_MAPPING_UNSUPPORTED`/`unsupported`, even
  for a unary target; no key convention is inferred.
- `fitted_models=None` or `registry=None` means input was not supplied and yields
  `not_checked`. An empty mapping means supplied but empty, not unavailable.
- A missing fitted model/parameter yields `not_checked`: no expectation can be
  established. A non-dictionary fitted model or nonnumeric fitted coefficient
  yields `unsupported`.
- A missing mapped registry entry, model, or named parameter, or an invalid stored
  model/coefficient shape, yields `failed`. Evidence distinguishes missing values
  from explicit nulls using presence flags.
- `value_kind="coefficient"` accepts a finite Python `int`/`float`, or the first
  item of a nonempty parameter list/tuple. It ignores subsequent flags, bounds,
  and optimizer indices. Booleans are not coefficients. Cached `variable_values`,
  `symbols`, `Cp_fits.x`, `Cp_fits.RSE`, and offset increment metadata are not
  coefficient sources; select the thermodynamic coefficient by name. `expression`
  and `temp_bounds` require literal mode so a bounds list cannot accidentally be
  treated as a coefficient record.
- `value_kind="literal"` compares detached JSON values, including expression
  text and temperature bounds. It performs no symbolic simplification, numerical
  expression evaluation, unit conversion, or normalization. Booleans and numbers
  are distinct; equal integer/float numeric values compare equal.
- Comparisons are **exact**, with no implicit tolerance or fit-acceptance policy.
  Only explicitly selected values are checked. Extra models, extra parameters,
  cached vectors, and diagnostic/provenance differences are not audited.
- Invalid API configuration/container types and selected nonfinite or non-JSON
  values raise errors rather than manufacturing scientific outcomes. Convert
  scientific objects explicitly. Unselected fit metadata is not serialized.

Example using isolated input dictionaries (not live assessment files):

```python
from libreCalphad.databases.endmember_audit import (
    AuditCheck, EndmemberTarget, audit_endmember_export,
)
from libreCalphad.databases.endmember_registry_audit import (
    compare_registry_model, compare_registry_parameter, compare_registry_alias,
)

target = EndmemberTarget("BCC_A2", (("FE",), ("VA",)))
fitted_models = {"einstein": {"theta": [300.0, "fit", 0]}}
stored_registry = {
    "FE": {"einstein": {"theta": [300, "fix"]}},
    "FE-BCC_A2": "GHSERFE",
}
checks = [AuditCheck(name, target) for name in (
    "registry.einstein", "registry.einstein.theta", "registry.stable_alias",
)]
findings = [
    compare_registry_model(
        checks[0], fitted_models, stored_registry,
        registry_key="FE", model="einstein",
    ),
    compare_registry_parameter(
        checks[1], fitted_models, stored_registry,
        registry_key="FE", model="einstein", parameter="theta",
    ),
    compare_registry_alias(
        checks[2], stored_registry,
        registry_key="FE-BCC_A2", expected_alias="GHSERFE",
    ),
]
report = audit_endmember_export(checks, findings)
assert report["summary"]["counts"]["passed"] == 3
assert report["summary"]["complete"] is True
# This has not checked native THETA, a loaded plugin, symbol contents, or Cp.
```

## Read-only loaded-reference adapter

`endmember_runtime_audit.compare_runtime_reference` returns one finding:

```text
compare_runtime_reference(
    check, registry, runtime_references, *, registry_key, runtime_key,
    runtime_name, build_expected, expectation_basis, comparison,
) -> AuditFinding
```

The caller supplies the **already-loaded** plugin or consumer dictionary. The
adapter does not discover/import/reload a plugin, access an entry point, or look
up ESPEI bindings. To check both plugin data and the dictionary bound in a
consumer such as ESPEI, declare separate checks and supply each table separately.
`runtime_name` labels the supplied table for evidence; it is not interpreted or
verified against the running process. Hashes/versions remain caller-supplied
report provenance.

`registry_key` and `runtime_key` are required explicit mappings. Runtime keys may
be strings or nested nonempty tuples of strings. For example, a caller can map
the compound target `B2, (("AL",), ("NI",))` to the runtime key
`("B2", (("AL",), ("NI",)))`. This preserves ordered sublattices in JSON evidence;
it does **not** imply that LCRefState currently accepts compound keys. Neither
stable element keys nor `(element, phase)` keys are inferred.

`build_expected` must be a side-effect-free caller-supplied function. It receives
a detached, strict finite JSON copy of the selected model dictionary or alias
string and returns the expected reference expression. Use the existing
`create_espei_custom_refstate_stable` for LCRefState model dictionaries; this
adapter does not replace its implementation or Debye safeguards. For alias
entries, supply a separate builder that reproduces the intended **whole** alias
wrapper, including bounds and fallback branches. Do not merely resolve the alias
to its stable expression: that would hide alias/mask transfer errors.
`expectation_basis` is required caller documentation of the builder, reference
convention, masks, and normalization; no such choices are guessed. Copying the
source protects it from accidental builder mutation, but the caller remains
responsible for preventing other builder side effects.

The comparison convention has no default:

- `symbolic_structure`: accepts SymPy expressions, supported SymEngine objects,
  and finite Python numbers. Known symbolic objects are converted to SymPy and
  compared by expression-tree equality; strings/arbitrary objects are **not
  parsed or implicitly stringified**. Evidence includes expression text and
  `sympy.srepr` structure, retaining symbol assumptions and numeric precision.
  There is no simplification, alias substitution, tolerance, or sampled
  thermodynamic evaluation. Algebraically equivalent expressions with different
  trees may fail, including integer/float representation differences. Conversion
  can canonicalize backend representation; this is not raw backend-tree identity.
- `exact_text`: requires nonempty expression strings on both sides and compares
  them exactly. Upstream text conversion is the caller's responsibility. This
  checks only text transfer, not mathematical validity or equivalence.

Missing input dictionaries or a missing registry source yield `not_checked`;
no expectation can be established from an absent source. Missing mappings,
builders, unsupported source/expression types, or a builder's
`NotImplementedError` yield `unsupported`. Once an expectation is established,
a missing runtime key or unequal supported expressions yields `failed`.
Nonfinite symbolic values and non-JSON source payloads raise errors, as do other
builder exceptions; they are not swallowed as mismatch results. Selected source
metadata must also be strict finite JSON because the entire selected entry is
copied; unrelated registry entries are not serialized.

Example with synthetic tables, using the existing model builder and an explicit
alias wrapper matching the current plugin convention (not loading that plugin):

```python
import symengine as se

from libreCalphad.databases.endmember_audit import (
    AuditCheck, EndmemberTarget, audit_endmember_export,
)
from libreCalphad.databases.endmember_runtime_audit import compare_runtime_reference
from libreCalphad.models.energy import create_espei_custom_refstate_stable

def expected_alias(alias):
    temperature = se.Symbol("T")
    return se.Piecewise(
        (se.Symbol(alias), se.And(temperature > 0, temperature < 10000.0)),
        (0, True),
    )

target = EndmemberTarget("BCC_A2", (("FE",), ("VA",)))
registry = {
    "FE": {"offset": {"HM": [100, "fix"], "SM": [2, "fix"]}},
    "FE-BCC_A2": "GHSERFE",
}
checks = [AuditCheck(name, target) for name in ("runtime.stable", "runtime.alias")]
synthetic_stable = {"FE": create_espei_custom_refstate_stable(registry["FE"])}
synthetic_phase = {("FE", "BCC_A2"): expected_alias(registry["FE-BCC_A2"])}
findings = [
    compare_runtime_reference(
        checks[0], registry, synthetic_stable,
        registry_key="FE", runtime_key="FE", runtime_name="synthetic.stable",
        build_expected=create_espei_custom_refstate_stable,
        expectation_basis="existing LC model builder; synthetic offsets only",
        comparison="symbolic_structure",
    ),
    compare_runtime_reference(
        checks[1], registry, synthetic_phase,
        registry_key="FE-BCC_A2", runtime_key=("FE", "BCC_A2"),
        runtime_name="synthetic.phase", build_expected=expected_alias,
        expectation_basis="alias symbol, 0<T<10000.0; zero otherwise",
        comparison="symbolic_structure",
    ),
]
report = audit_endmember_export(checks, findings)
assert report["summary"]["counts"]["passed"] == 2
```

A mismatch can indicate stale loaded data **or** a wrong mapping, builder, or
representation convention; it does not diagnose caching by itself. A pass does
not prove that a referenced stable symbol exists/has the right expression, that
native terms were exported, or that Cp/G/H/S agree. Declare stable-expression and
phase-alias checks separately; do not treat matching plugin/consumer dictionaries
as complete export validation.

## Read-only native seed adapters

The functions in `endmember_native_audit.py` consume an already-loaded pycalphad
`Database` and return one `AuditFinding` per declared check:

| Function | Scope |
|---|---|
| `compare_native_parameter(check, fitted_models, database, *, parameter_type, temperature_bounds, normalization_basis, parse_expression=None, forbidden_parameter_types=())` | Direct order-zero parameter records for the exact phase and ordered endmember. |
| `compare_native_magnetic_p(check, fitted_models, database, *, hint_name, expectation_basis)` | Named fitted `xiong.p` versus an explicitly selected phase-wide hint. |
| `compare_native_phase_hint(check, database, *, hint_name, expected, expectation_basis)` | Exact literal equality of one explicitly selected phase-wide hint. |

The fitted dictionary must already be selected for the endmember. Native source
mappings are `einstein.theta` → `THETA=ln(theta)`, `xiong.beta` → `BMAGN`,
`xiong.Tc` → `TC`, `xiong.Tn` → `NT`, and `two-state.expression` → `GD`.
Named coefficients may be finite Python numbers or parameter records beginning
with a number; flags, optimizer indices, `symbols`, and `variable_values` are not
coefficient sources. Nonpositive Einstein theta raises an error. A Debye model
makes the THETA check `unsupported`, even if Einstein is also present: Debye
theta is never silently exported as Einstein THETA. Checking another individual
native parameter does not establish that a Debye-containing fit can be exported.

`temperature_bounds=(lower, upper)` is required. The expected native parameter
is its fitted value on `[lower, upper)` and zero elsewhere, matching the current
exporter's wrapper when `(0, 10000)` is explicitly supplied. The comparison uses
exact SymPy-tree equality after known symbolic backend conversion, including
branch masks and numeric precision. THETA uses `math.log`; floating-log/backend
representation differences may produce a mismatch. No numerical tolerance,
algebraic simplification, or reference-symbol substitution is applied.

`normalization_basis` is required caller documentation, **not a verified unit
conversion**. The checks compare raw parameter values; they do not multiply or
divide by site ratios, atom counts, formula units, or a molar factor. Seed site
ratios are included in evidence. The caller must establish that its selected fit
and raw parameter convention correspond; compound normalization must not inherit
Fe assumptions. Species/vacancy labels and sublattice order are preserved.

For GD, the caller supplies a side-effect-free `parse_expression(text)` for its
**trusted** fitted expression text. The adapter never chooses a parser or parses
strings implicitly. Do not use an evaluating parser on untrusted text. The
parser must return a supported symbolic expression; the adapter then substitutes
each free coefficient by its actual symbol/name from the fitted dictionary.
`T` and `P` remain independent variables. Missing named coefficients remain
`not_checked`; caches never fill gaps. Parser `NotImplementedError` is
`unsupported`; other parser errors propagate. Parsed source structure and the
named coefficient values are recorded explicitly in evidence.

The adapter validates that the target is allowed by the seed phase. Only exact
direct records are selected: wildcard contributions, ordered/disordered-phase
inheritance, interactions, and effective Model summations are **not** validated.
A missing direct entry fails even if some inherited/wildcard expression might
apply in a full Model. Missing phases and invalid constituent arrays also fail.
Missing inputs or unavailable fitted expectations remain `not_checked`;
unsupported fitted/native expression shapes remain `unsupported`. Selected
nonfinite or non-JSON evidence raises errors rather than becoming a pass.

Multiple records are never silently summed, chosen, or overwritten: identical
duplicates fail with `NATIVE_PARAMETER_DUPLICATE`, differing supported expressions
with `NATIVE_PARAMETER_CONFLICT`, and unexpected direct parameter orders with
`NATIVE_PARAMETER_ORDER_CONFLICT`. Optional `forbidden_parameter_types` declares
additional absence assertions for this same target; a found type fails with
`NATIVE_FORBIDDEN_PARAMETER_PRESENT`. **TC and NT can legitimately coexist** and
are not mutually exclusive by default. Declare a forbidden branch only when the
assessment requires its absence.

Magnetic `p` and activation hints require separate checks. For the current
pycalphad model, callers can explicitly select
`ihj_magnetic_structure_factor` for fitted `p`, and separately expect
`ihj_magnetic_afm_factor=0` for Xiong activation. Equality of these hints does not
validate the installed magnetic formula, gas constant, melt masking, or total
Cp. The adapter never changes a phase-wide hint to accommodate one endmember.

Example with an isolated compound seed constructed in memory (no file I/O or
ESPEI generation):

```python
import math
from pycalphad import Database, variables as v
import symengine as se

from libreCalphad.databases.endmember_audit import (
    AuditCheck, EndmemberTarget, audit_endmember_export,
)
from libreCalphad.databases.endmember_native_audit import compare_native_parameter

seed = Database()
seed.elements.update(("AL", "NI"))
seed.species.update((v.Species("AL"), v.Species("NI")))
seed.add_phase("B2", {}, (2, 1))
seed.add_phase_constituents("B2", [["AL"], ["NI"]])
target = EndmemberTarget("B2", (("AL",), ("NI",)))
seed.add_parameter(
    "THETA", target.phase, target.constituent_array, 0,
    se.Piecewise((math.log(300), se.And(v.T >= 0, v.T < 10000)), (0, True)),
)
check = AuditCheck("native.THETA", target)
finding = compare_native_parameter(
    check, {"einstein": {"theta": [300, "fix"]}}, seed,
    parameter_type="THETA", temperature_bounds=(0, 10000),
    normalization_basis="synthetic raw native theta; no molar scaling",
)
report = audit_endmember_export([check], [finding])
assert report["summary"]["counts"]["passed"] == 1
assert report["findings"][0]["evidence"]["site_ratios"] == [2, 1]
# This checks parameter transfer only, not compound Cp or reference conventions.
```

## Serialization and provenance

The returned dictionary has five top-level fields:

| Field | Contents |
|---|---|
| `schema_version` | Currently `"1.0"`, identifying this report contract. |
| `scope` | Ordered list of declared check IDs and targets. |
| `summary` | Overall status, completeness, planned count, and counts by finding status/severity. |
| `findings` | Ordered supplied or generated results with detached JSON evidence. |
| `provenance` | Caller-supplied source hashes, revisions, versions, or other explicit metadata. |

Expected/observed values, evidence, and provenance must be JSON-compatible, with
string dictionary keys and finite numbers. Convert arrays/scientific scalar
objects explicitly and represent symbolic expressions as strings with their
comparison convention recorded separately. Report nonfinite observations with
an explicit representation, such as `{"kind": "nonfinite", "value": "Infinity"}`,
rather than a nonstandard JSON numeric literal. Unsupported objects, cycles, and
nonfinite numbers raise errors; they are not silently stringified or discarded.

The builder returns a detached snapshot and does not mutate inputs. Identities
are frozen; findings copy their JSON payloads on construction and again when
building reports. Payload dictionaries themselves are not deeply immutable.
Callers may format or serialize the returned dictionary without changing the
original findings. No timestamp, machine path, installed dependency version, or
repository state is collected automatically. With the same plan and findings,
the builder produces the same content.

## Next implementation stages

1. Add a thin FE driver that handles explicit paths, provenance collection, and
   output formatting. Keep FE-specific choices outside this library module.
2. Add separate thermodynamic comparisons, generation, acceptance policies, and
   promotion operations only as authorized. The report architecture implements
   none of these operations by itself.

For future integration, audit fitted-model diagnostics when only a fit exists,
audit export once registry/database inputs are available, and validate
thermodynamics after generation. Missing later-stage checks must stay explicit,
not be interpreted as successful comparisons.
