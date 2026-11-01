# Read-only planning of staged endmember integration

This is the first integration chunk: a scoped **change-set contract** and a
**read-only three-way planner**. It does not apply a plan, write a database/registry,
fit coefficients, approve a candidate, or install anything. Planning is separate
from the existing [full-database review workflow](endmember-implementation.md).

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
`application_status="not_implemented"`. There is **no application function or live
installation command** in this chunk, and no status implies scientific eligibility.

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
does not reread paths. Additional scientific review, multi-change composition,
application/report generation, approvals, and coordinated installation are future
chunks. No changes to live inputs or historical completed bundles are needed here.
