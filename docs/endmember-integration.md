# Planning and applying staged endmember integration

The scoped **change-set contract** and **read-only three-way planner** now have a
separate, explicitly authorized application operation. Application reuses the
existing [full-database review](endmember-implementation.md); it does not introduce
a second scientific review stage, refit coefficients, or install anything live.

On the user's explicit decision to promote fits into a named target thermodynamic
dictionary, follow the [candidate retention policy](candidate-fitting.md#candidate-artifact-retention):
retain one most recent selected compatible Cp/Gibbs pair for that target rather
than the three-per-fit-type active history. Verify its lineage and pin any older
source still required by retained review/application evidence until safe archival
or consolidation. Planning, previews, and application APIs do not prune folders.
Integration bundles, receipts, and backups are outside candidate-history cleanup;
the promotion decision does not bypass scoped application or live-installation gates.

## APIs and input ownership

`libreCalphad.databases.endmember_integration` provides:

- `build_endmember_change_set(baseline, proposed, *, plan, baseline_registry,
  proposed_registry, source_id, source_mode, review_findings=(), limitations=(),
  review_phases=(), review_registry_keys=())` snapshots supplied loaded databases
  and registries. `proposed` must be a **full scoped review copy**, not an isolated
  unary generation database. All content outside the selected records, symbols,
  and registry keys must match the baseline. Model generation remains producer-owned;
  this API does not replace LCRefState with direct Gibbs integration.
- `EndmemberChangeSet.to_dict()` returns detached strict-JSON evidence.
  `EndmemberChangeSet.from_dict(snapshot)` checks the schema and content hash without
  parsing/evaluating the saved symbolic expression strings. The object retains no
  mutable references to caller databases, dictionaries, or supplied findings.
- `plan_endmember_integration(change_set, current, *, current_registry)` compares
  the captured baseline/proposal with the caller-supplied current destination.
  It returns finite JSON evidence, never a modified database.

The source identifier, preview/review mode, exact implementation scope, before/after
values, source review findings and limitations, baseline/proposal fingerprints, and
shared-symbol inventory travel with the change set. Targets remain phases plus
**ordered constituent arrays**, including vacancies and compounds; there are no Fe
key conventions, reference phases, site-ratio conversions, or implicit normalization.

The scope uses `EndmemberImplementationPlan` and retains its current restrictions:
one order-zero generated record per selected parameter type; duplicate/nonzero-order
selected records and undeclared symbol dependencies are refused. Declared absent
parameter types must already be absent; absence is not deletion authorization.
Phase definitions/hints, SER metadata, unselected parameters, and registry entries
must be preserved in the source proposal. New scoped records/symbols/registry entries
can have an explicitly absent baseline; JSON null is not absence.

## Reading an existing completed review bundle

File reading is separate, in
`libreCalphad.databases.endmember_integration_io.load_endmember_change_set`:

```python
from pycalphad import Database
import json

from libreCalphad.databases.endmember_integration_io import load_endmember_change_set
from libreCalphad.databases.endmember_integration import plan_endmember_integration

changes = load_endmember_change_set(
    "/path/to/candidate-results/fe-bcc-context-002",
    trusted_inputs=True,
    # Explicit comparator phases and registry keys extend freshness coverage.
    review_phases=["FCC_A1", "LIQUID"],
    review_registry_keys=["FE-FCC_A1", "FE-LIQUID"],  # Must exist in supplied inputs.
)

current = Database("/path/to/current-full-assessment.xml")
with open("/path/to/current/LCRefstates.json") as stream:
    registry = json.load(stream)
integration = plan_endmember_integration(changes, current, current_registry=registry)
print(integration["status"])
print(integration["review_freshness"])
```

This example is not authorization to read or modify a live assessment. All paths
are explicit. `trusted_inputs=True` is required because the normal XML database
loader parses symbolic content. Hash verification provides integrity, **not
authentication, sandboxing, or scientific acceptance**. Direct object construction
records `integrity="not_checked_supplied_objects"`; it cannot claim file verification.

The loader supports complete `hypothetical_preview` and `implementation_review`
bundles produced by the existing implementation runner, not fit candidates or
thermochemical trial bundles. It verifies every manifest artifact, absence of
`.incomplete`, fixed output roles, agreement between the two plan declarations,
and the saved baseline database/registry input hashes. Missing, unlisted, symlinked,
escaping, tampered, or concurrently changed artifacts are refused. It rechecks all
bytes before returning. Duplicate JSON keys are refused. Reading has no writes,
plugin discovery, plugin imports, or fitting side effects.

The default `source_xml_relative_tolerance=0` also requires exact normalized
preservation of unselected source content. Some XML writers round an unselected
coefficient during the staged round-trip. For such sources, callers may explicitly
set `source_xml_relative_tolerance=1e-8` (or a smaller nonzero value) **only within
the source's recorded passed `full_database_XML_preservation` tolerance**. The
loader reconstructs the intended scoped proposal using the original baseline's
unselected records/symbols and freshly verifies the entire serialized source
against it. Phase metadata, branch conditions, masks, exponents, and registry entries
remain exact. An unsupported/out-of-tolerance change is still refused.

`source.XML_serialization_normalization` records the effective tolerance, both
structural fingerprints, changed unselected symbols/parameter groups, and the
fresh preservation check. Original bundle bytes/hashes are unchanged. File application
repeats that same reconstruction/check from the verified source artifacts; use the
file wrapper for this opt-in workflow. Direct object application still requires the
exact intended proposed-source fingerprint. This is
an explicit **source-serialization allowance**, not tolerance for destination edits:
three-way conflict detection and relevant-context freshness still compare against
the intended baseline/proposal with zero numeric tolerance. Output XML serialization
is checked separately using `xml_relative_tolerance`, as described below.

All source artifact hashes and the manifest hash are captured, including experimental
and plot artifacts not interpreted by this first planner. The saved implementation
diagnostics and unresolved checks are carried forward. A loaded preview remains a
preview: neither loading nor a conflict-free plan acknowledges shared effects.
When present, candidate/trial snapshots retain optimizer failures and unresolved
conventions; context summaries retain declared comparisons, coverage, per-source
metrics, and limitations. Context rows/plots remain bound by their artifact hashes,
not recomputed or treated as new validation. Source software versions are retained.

## Three-way results

Each selected parameter group, symbol, and registry entry is classified separately:

| Entry status | Meaning |
|---|---|
| `ready` | Current equals baseline; the proposal differs. |
| `already_applied` | Current already equals a changed proposal value. |
| `unchanged` | Baseline, proposal, and current agree. |
| `conflict` | Current agrees with neither expected state, or a no-op scoped resource changed. |

The overall `status` is `conflict` if any resource or guard conflicts; otherwise
`ready` if changes remain, `already_applied` if all changed resources are present,
or `no_changes` for an unchanged proposal. Partial application is represented per
entry, not silently overwritten or interpreted as a completed installation.
Every result retains `assessment_status="unapproved"` and
`application_status="not_performed"` (formerly `not_implemented`). Planning never
applies its result. The separate application functions below do not imply scientific
eligibility, acceptance, or live installation.

Unrelated edits remain untouched in caller-owned current objects. Guards check the
selected phase definition/hints/constituents, **all supplied SER metadata**
(conservatively), declared absent types, and unchanged unselected symbols required
by proposed expressions. Guard failures conflict even if the selected replacements
are already present. There is no automatic symbolic merge or conflict resolution.

Expression comparisons are `representation_normalized` with **zero** relative and
absolute numeric tolerance. Equal integer/float storage and commutative order do
not create conflicts; even small numeric edits do. Masks, branch priority,
exponents, and symbol assumptions remain significant. There is no algebraic
simplification or thermodynamic equivalence claim. Non-expression metadata and
registry input structure are conservative/exact. Database/record snapshots ignore
parameter-table document IDs and preserve duplicate multiplicity.

Numeric Infinity/-Infinity is allowed only at endpoints of two-item registry model
`temp_bounds`. Reports encode these explicitly in strict JSON. Typed input evidence
keeps a numeric bound distinct from a string or pre-existing report tag; neither is
decoded into a number. Nonfinite Gibbs values and coefficients remain refused.

## Review freshness is distinct from conflicts

The planner recomputes direct/transitive shared-symbol consumers against the
current destination and the scoped hypothetical proposal. A new/removed/changed
consumer invalidates the previous structural review context, even when no selected
resource conflicts. Changing a shared consumer's native parameter or a comparator
phase's dependencies can also make the review stale without causing a write conflict.
Consumer thermodynamics remain `not_checked`; inventorying is not evaluation.

Structural freshness includes:

- The selected phase and phases with inventoried shared-symbol consumers.
- Explicit additional `review_phases` (such as FCC and LIQUID comparator phases).
- All records in those phases, transitive expression dependencies, phase definitions,
  and supplied SER metadata.
- Selected registry keys plus explicit `review_registry_keys`.

No registry-key convention or comparator meaning is inferred. Normalizing known
scoped resources to the captured before/after states avoids false staleness merely
because some changes are already applied. Conflicting scoped edits still mark
the review stale. Source findings may be empty or failed; unchanged structural
context does not turn missing findings into passes.

`review_freshness.status` is `unchanged` or `stale`, with explicit reasons and scope.
It is **not independent experimental validation**, a check that external datasets
remain unchanged, a software-version compatibility guarantee, or proof of physical
correctness. Reload the source bundle to recheck its integrity; the detached planner
does not reread paths. Multi-change composition and coordinated live installation
remain separate future work. Historical completed bundles are never rewritten.

## Scoped application: reuse the review, do not repeat it

`apply_endmember_integration` in `endmember_integration` returns detached database
and registry copies plus an application receipt:

```python
from libreCalphad.databases.endmember_integration import apply_endmember_integration

# Use the original trusted proposed database/registry, not the text expressions
# in changes.to_dict(). Hashes bind the explicit application decision to this
# exact change set and the destination fingerprint from planning.
applied_database, applied_registry, receipt = apply_endmember_integration(
    changes, current, proposed,
    current_registry=registry, proposed_registry=proposed_registry,
    authorized_change_set_sha256=changes.to_dict()["sha256"],
    expected_current_sha256=integration["current_sha256"],
    application_reason="Apply this reviewed scope to the selected destination copy",
    acknowledge_nonconverged=True,  # Required if source diagnostics report it.
    acknowledge_shared_symbols=False,  # A source preview cannot acknowledge effects.
)
```

The operation verifies the full proposed-source fingerprint, replans against current
inputs, and refuses conflicting resources/guards, a changed destination fingerprint,
or stale relevant context. It then uses the existing scoped-transfer functions and
verifies that the result is exactly the authorized overlay, preserving unrelated
current edits. It never parses expression evidence, reruns LCRefState/ESPEI, fits
coefficients, evaluates thermodynamic properties, or regenerates plots.

Source context endpoint phases must all be covered by the change set's freshness
scope. If they are missing, reload with explicit `review_phases`; this prevents
reusing interphase findings while silently omitting their comparator dependencies.
Registry freshness coverage still uses explicit `review_registry_keys`, not inferred
unary mappings. Stale relevant findings require reconsideration outside this
operation; unrelated edits do not require another scientific staging run.

Authorization to transfer records is not scientific acceptance. The receipt remains
`assessment_status="unapproved"`, with `application_status="applied_to_detached_copy"`
and `installation_status="not_performed"`. Known non-convergence requires a fresh
`acknowledge_nonconverged=True`; its diagnostics and other unresolved findings are
preserved. Non-preview shared effects require a fresh
`acknowledge_shared_symbols=True`, even for already-applied resources. A hypothetical
source remains `mode="hypothetical_preview"` and refuses shared-effect acknowledgment;
there is no implicit preview-to-implementation conversion. Otherwise the output
mode is `scoped_application`, with the original source mode retained in provenance.
Empty source findings remain `not_checked_no_findings`, not a successful review.

## Optional file application

`endmember_integration_io.apply_endmember_integration_files` is a thin file wrapper:

```python
from hashlib import sha256
from pathlib import Path
from libreCalphad.databases.endmember_integration_io import (
    apply_endmember_integration_files,
)

destination = Path("/path/to/current-full-assessment.xml")
registry_path = Path("/path/to/current/LCRefstates.json")
receipt = apply_endmember_integration_files(
    changes,
    source_bundle="/path/to/candidate-results/fe-bcc-context-002",
    current_database=destination,
    current_registry_file=registry_path,
    output_directory="/path/to/integration-results/fe-bcc-001",  # New directory.
    authorized_change_set_sha256=changes.to_dict()["sha256"],
    expected_database_sha256=sha256(destination.read_bytes()).hexdigest(),
    expected_registry_sha256=sha256(registry_path.read_bytes()).hexdigest(),
    application_reason="Transfer the reviewed scope without repeating the review",
    trusted_inputs=True,
    acknowledge_nonconverged=True,
)
```

This example grants no authorization to operate on live inputs. Use the exact hashes
from the destination selection being authorized; they are optimistic concurrency
checks, not reviewer identity/signatures or physical acceptance criteria.

File application requires a hash-verified source change set, reloads the source
bundle with the same declared review scope, and checks full change-set equality.
Both current files must match caller-supplied raw-byte hashes. Only the original
trusted source XML/registry is loaded; report strings are never executable models.

Outputs require a **new directory with an existing parent**, outside the completed
source bundle. All preconditions are checked before creating it. The wrapper writes:

- `database.xml` / `LCRefstates.json`, or `preview.xml` / `registry-preview.json` for
  a hypothetical source: coordinated copies, never live replacements.
- `inputs/current.xml` / `inputs/LCRefstates.json`: exact destination input bytes.
- `change-set.json` / `source-manifest.json`: the exact scope and source hash binding.
- `application.json`: authorization reason, source findings, planning, review reuse,
  transfer checks, and full XML/registry serialization-preservation results.
- `manifest.json`: last-written completion marker with all artifact hashes.

There is **no new scientific report, plot generation, or acceptance gate**. The
existing report remains in the source bundle and is identified by its verified
artifact hash. These application outputs are not a new producer/staging bundle;
feeding them back into the source-bundle loader is not supported by this API.

XML preservation checks all parameters, symbols, and metadata. It defaults to
`xml_relative_tolerance=1e-8`, absolute tolerance zero; callers can explicitly use
zero. This is serialization tolerance, never conflict tolerance or thermodynamic
equivalence. Registry input types/values must survive serialization exactly. Registry
artifacts preserve allowed numeric infinite temperature bounds; receipts/manifests
remain strict finite JSON with explicit bound tags.

The wrapper rechecks source artifacts and both current input bytes before completion.
Failures after output creation preserve `.incomplete`, the receipt with unavailable
checks, and partial evidence; they do not overwrite existing destinations or delete
failed outputs. Completion requires `manifest.json` and no `.incomplete` marker.
Do not commit generated application outputs or install either destination without
separate explicit authorization. Atomic live updates across two repositories are
not provided here.
