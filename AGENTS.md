# AGENTS.md

## General Instructions

- Prioritize work on the LC-steels database. Treat known errors in `mf-steel.tdb` as out of scope unless a task explicitly asks to address them.
- Do not investigate or add regression tests for results generated from `mf-steel.tdb` in `mf-steel_validation` unless explicitly requested. Continue to run and address failures in the existing test suite for code you change.
- For LC-steels assessments, fit experimental CPM data using `heat_capacity.py` and ESPEI-datasets before using ESPEI to fit the database. Do not directly adjust thermodynamic parameters unless explicitly requested.
- Keep generated fit plots, fitted parameters, and database outputs separate from source inputs. Review results before using them downstream, and do not commit generated results unless explicitly requested.
- Make focused, minimal changes that directly address the requested task.
- Preserve existing behavior unless the request explicitly requires changing it.
- Follow the existing project structure, naming conventions, formatting, and coding style.
- Do not modify generated files, dependency lock files, or unrelated files unless necessary.
- Do not introduce new dependencies unless they are required and justified.
- Prefer clear, maintainable code over clever or overly abstract implementations.
- Add or update tests when behavior changes, where an appropriate test suite exists.
- Run relevant formatting, linting, type-checking, and test commands when available.
- Report files changed, the behavior changed, and any validation performed.
- Ask for clarification when requirements are ambiguous or when a change could alter public behavior.
- Avoid exposing secrets, credentials, private paths, or other sensitive data in code, logs, tests, or documentation.

## Candidate-fit results

- Use `libreCalphad.fitting` for candidate result contracts and `fit_heat_capacity_candidate` for fit-only Cp runs on caller-selected data; see `docs/candidate-fitting.md`. Fitting does not persist, export, or approve results. Use the separately invoked `save_candidate` for new-directory review bundles. Keep numerical fitting and acceptance/promotion separate. Importing the package must not load scientific engines/plugins; scientific dependencies load only when fitting/plotting is invoked, without ESPEI/plugin discovery.
- Supply named fitted/fixed coefficients explicitly, not optimizer indices or legacy model instruction lists. Numerical validity covers only finite supplied coefficients/objective and nonempty finite predictions, not physical validity or thermodynamic parity. Preserve optimizer failure diagnostics; all-fixed evaluation is `not_optimized`, never optimizer convergence.
- Preserve nonfinite failed-fit numbers as explicit tags in strict-JSON snapshots. Provenance/configuration bounds must be explicitly encoded separately from numeric coefficients. Do not alter live FE scripts, assessment inputs, or companion registries when extending only the contract.
- The Cp adapter shares preparation/evaluation helpers with the legacy fitter. Preserve its numerical objective, optimizer settings, initial melting cutoff, and synthetic targets (including the duplicated final point) until separately authorized to change them. Record aligned objective rows and synthetic masks, original/returned configurations, caller-declared normalization, and reported/recomputed objectives. Derive predictions from returned named values, not caches; keep caller metadata separate from generated evidence.
- Use `build_fit_diagnostics` for descriptive in-sample Cp review, separating experimental and synthetic scopes, zero constraints, missing/partial coverage, reference/temperature contributions, and explicit-bound flags. Do not infer backend-default bounds, statistical uncertainty, validation, or acceptance. Save plots from supplied rows only; unavailable evidence gets explicit placeholders. `save_candidate` refuses existing destinations and requires an existing parent. A complete bundle requires `manifest.json` and no `.incomplete` marker; failures preserve partial evidence without overwriting/deleting it. Do not commit generated review bundles unless explicitly requested.
- `FE-fit-bcc.py` is the explicit-path fit-only driver (`--datasets`, `--models`, `--output-dir`); it must be inert on import and must not discover ESPEI/reference plugins. Its narrow unary CPM JSON reader selects active exact BCC_A2/FE-VA/CPM records without normalization, records relative source names/hashes, and rejects configured Xiong p unless fixed at 0.37. Save failed numerical candidates before returning exit 1; exit 0 means converged/all-fixed, not acceptance. Preserve the former combined body and its isolated regressions in `FE-fit-bcc-legacy.py` / `test_fe_bcc_legacy.py`; its acknowledgment flag is not export approval. Never connect the new driver to that archive or automatically update shared fit artifacts, assessment files, or audit plans.

## Unary reference-state export

- Use the companion `librecalphad-refstates` repository (normally a sibling checkout) and its ESPEI `LCRefState` plugin for fitted unary Gibbs reference states. Follow `docs/unary-reference-state-export.md`; do not replace this architecture with direct unary `G` writes without explicit approval.
- Export is coordinated across two destinations: `LCRefstates.json` for the Gibbs terms assembled by `create_espei_custom_refstate_stable`, and the database for native `THETA`, `BMAGN`, `TC`/`NT`, and `GD` parameters via `upsert_db_param_from_models`. Neither destination alone is a complete export.
- Map the stable element model to the bare element key (for example `FE`), its stable-phase alias to `FE-BCC_A2: "GHSERFE"`, and other unary phase models to `ELEMENT-PHASE` keys. Do not copy the nested `_fitted_params.json` wholesale into the plugin registry or add the stable Gibbs expression twice.
- Treat `LCSERparams.json` as separate reference metadata (`phase`, `mass`, `H298`, `S298`), not as fit parameters or automatic offset corrections. Establish the energy/entropy reference convention before updating it.
- Review optimizer diagnostics before promoting results. Preserve fitting metadata for provenance, but use named thermodynamic coefficients rather than optimizer indices or cached `variable_values` to define exported expressions.
- After approved registry changes, generate in a fresh Python process. `reload(espei)` is insufficient. Also inspect the seed database: ESPEI preserves existing `GHSER` symbols, unary `G` parameters, phase definitions, and SER entries, which can prevent new reference data from taking effect.
- Do not assume native magnetic and two-state contributions match the fitter. Check fitted `p`, the installed magnetic formula, gas constants, melt masks, site-ratio normalization, and double counting. Phase-wide magnetic hints affect other endmembers; do not change them globally to accommodate one unary fit without approval.
- Validate fitted Cp against pycalphad Cp before and after XML round-trip, including branch boundaries, then validate H/S reference conventions separately. Keep Debye export safeguards; do not silently drop unsupported contributions.
- Treat companion registry edits and database outputs as separate, explicitly authorized assessment changes. Preserve pre-existing work in both repositories and commit only requested source/documentation changes in each repository.
- Use the separately invoked `FE-review-bcc.py` / `fitting.unary_trial` for disposable stable-unary thermochemical trials; see `docs/thermochemical-trials.md`. Require a complete hash-verified candidate, matching definitions, trusted plugin inputs, explicit target/basis/reference/scales, review reason, and acknowledgment of non-convergence. Stage copied LCRefState source/resources and generate in fresh processes; replace only selected unary G/stable symbols in disposable seeds via ESPEI. Preserve SER, phase hints, unrelated records, source inputs, and candidate status. Do not promote trial outputs automatically.
- Use `fit_thermochemical_offsets` for supplied-row joint affine corrections `delta_G=delta_H-T*delta_S`; preserve Cp coefficients. Same-phase DH/DS temperature increments have exactly zero offset sensitivity; retain their diagnostics but never use them to manufacture anchors/rank. Keep interphase/formation conventions separate. Require explicit positive scales/weights and rank two before applying offsets; do not infer uncertainties or higher-order corrections. Compare generated Cp with the saved fit, evaluate properties before/after XML, and report unresolved reference/SER conventions separately from in-sample experimental agreement.
- Thermochemical trials write self-contained `report.html` with escaped dynamic text, inline styles, and all seven PNGs embedded as data URLs (no JavaScript or remote assets). Retain standalone plot files and hash both plots and HTML in the manifest. Do not alter the input Cp candidate's Markdown contract or rewrite completed bundles to change report format.
- Use `databases.endmember_implementation` for explicit-scope transfer of producer-generated records/registry entries into detached full-database copies; see `docs/endmember-implementation.md`. Targets are ordered endmembers, including compounds, with explicit site ratios, symbols, parameter types, registry keys, and reference/basis declarations. Do not infer unary mappings in the core, import entire trial databases, integrate an alternate unary G, drop undeclared contributions, or change phase hints/SER. pycalphad's `Database.__deepcopy__` shares metadata/symbols: use the detached-copy helper for implementation/evaluation.
- `fitting.unary_implementation` is the first producer: consume a complete hash-verified explicit baseline/corrected trial stage, reconstruct named candidate/offset models, regenerate LCRefState in isolation/fresh processes, and transfer only selected records into a new full XML review bundle. Require fresh non-convergence/trusted-input acknowledgments and explicit acknowledgment of inventoried shared-symbol consumers. Preserve all unselected records/registry entries; structural preservation does not establish unchanged alloy/interphase thermodynamics. Compare saved/regenerated/full/XML target properties, retain fitted-Cp discrepancies and unresolved conventions, and check all stored records after XML. No live promotion or generated-bundle commits without separate approval.

## Endmember audit reports

- Use `libreCalphad.databases.endmember_audit.audit_endmember_export` for reusable report assembly; see `docs/endmember-export-audit.md`. The current function assembles supplied findings, not model/registry/database comparisons. Do not claim it has validated an export by itself.
- Identify targets by phase and ordered sublattice constituent array, not by a unary element name. Support compound endmembers and preserve vacancy/species labels; do not infer reference phases, site ratios, or normalization from Fe conventions.
- Declare check scope explicitly. Missing results must remain `not_checked`; empty or unsupported scopes must not become passes. Status, completeness, severity, and assessment approval are distinct concepts.
- Keep comparison logic and I/O outside the report builder. Findings/provenance must serialize as strict finite JSON snapshots; convert scientific objects explicitly. Test future adapters using isolated unary and multi-component fixtures before applying them to live assessments.
- Accept numeric Infinity/-Infinity as endpoints of two-item model `temp_bounds` sequences in fit/registry inputs; preserve them for builders and numeric literal comparisons. Encode infinite bound evidence explicitly as `{"kind": "nonfinite", "value": "Infinity"}` (or `"-Infinity"`) in strict JSON reports. Do not replace bounds with arbitrary cutoffs, decode strings/tags into numbers, or allow NaN/infinite coefficients. Runtime structural comparisons may retain signed infinity only as direct relational endpoints, not Gibbs values. Plans/native windows remain finite.
- Stored-registry checks use `endmember_registry_audit.py` with explicitly selected endmember model dictionaries and registry keys. Model presence, exact named coefficient/literal transfer, and symbol alias equality are separate checks; they do not establish plugin/export support or thermodynamic parity. Do not infer key conventions, use cached optimizer vectors as coefficients, or turn unavailable inputs/unsupported mappings into passes.
- Loaded-reference checks use `endmember_runtime_audit.compare_runtime_reference` with supplied runtime dictionaries, explicit source/runtime keys, a side-effect-free expectation builder, and a declared comparison convention/basis. Do not discover/import/reload plugins in the adapter. Preserve full alias masks and Debye builder safeguards; structural/text equality is not algebraic/thermodynamic parity or proof of cache staleness. Audit plugin and consumer bindings as separate declared checks.
- Native parameter comparisons default to `representation_normalized`; runtime checks may explicitly select it. Ignore equal-value integer/float storage, commutative operand ordering, and reversed relational spelling. Normalized numeric expression values use default `relative_tolerance=1e-8`, symmetric max-magnitude scaling, and no absolute tolerance; expose per-check overrides including zero. Keep masks/conditions, exponents, unconditional fallbacks, Piecewise priority, symbol assumptions, and noncommutative order exact. Match commutative operands one-to-one without assuming tolerant closeness is transitive. Keep original structures, `raw_structure_equal`, and effective tolerances in evidence. `symbolic_structure`/`exact_text`, registry transfers, and phase hints remain exact; normalization/tolerance is not algebraic/thermodynamic parity.
- Native seed checks use `endmember_native_audit.py` on supplied loaded databases. Declare parameter windows and raw normalization bases; do not infer compound scaling, resolve symbols/inheritance, or sum duplicates. GD uses a caller-selected trusted parser and named coefficient substitution, never optimizer caches. Compare fitted magnetic `p` and activation hints separately without changing phase-wide hints. TC and NT may coexist; only caller-declared forbidden types imply an absence requirement. Native transfer passes are not effective-Model or Cp validation.
- Use the explicit-plan `endmember_audit_runner.py` for reusable orchestration/file I/O and the thin FE `audit_export.py` wrapper for FE builders/target rules. Confirm live seed/scope/bounds/normalization before a live run; the example plan has null sources and is not approval. Runtime tables must be supplied already loaded (the CLI never discovers/imports/reloads plugins). Use new, separate report directories, preserve source files, and do not commit generated audit results unless requested. Registered `trusted_sympy` GD parsing is opt-in for trusted inputs only.
- Maintain the human-readable audit walkthrough and source example in `libreCalphad/examples/endmember_export_audit/` as the canonical usage guidance, with technical contracts in `docs/endmember-export-audit.md`. Update the guide, example, links, and relevant tests together when check kinds/options, schemas, callbacks, CLI/report behavior, or limitations change. Keep assessment READMEs to assessment-specific details and a link to the shared guide; do not place generated reports in examples.

## Python Guidelines

- Use idiomatic Python and keep compatibility with the project's configured Python version.
- Prefer type hints for new or modified public functions when consistent with nearby code.
- Use descriptive names and keep functions small and single-purpose.
- Raise specific exceptions with actionable error messages.
- Do not use mutable objects as default argument values.
- Avoid broad exception handling unless errors are intentionally being handled or re-raised with context.

## Testing Guidelines

- Create or update appropriate unit tests for each code change.
- Tests should cover the requested behavior and relevant error cases.
- Run the focused unit test or tests covering the change and confirm they pass before running the full test suite.
- Run the complete test suite after focused tests pass.
- Report the focused test command, full test-suite command, and their results.
- Tests should be deterministic and independent of network access, local machine configuration, and execution order.
- Do not weaken or remove existing tests merely to make a change pass.
- Use temporary directories and fixtures for filesystem interactions where possible.

## Documentation Guidelines

- Update documentation when public APIs, configuration, command-line behavior, or user-facing workflows change.
- Update `AGENTS.md` when new repository-specific guidance would be useful; keep it current as workflows and priorities evolve.
- Keep comments focused on intent and non-obvious decisions rather than restating code.

## Repository instructions for coding agents

- After each completed change to this repository, create a git commit containing that change before reporting completion. If a request involves multiple related edits, commit them together once they have been verified.
- Before committing, inspect `git status`, `git diff`, and recent commits. Stage only files belonging to the change; leave unrelated or pre-existing work untouched.
- Run checks appropriate to the change and use a concise commit message consistent with repository history. If checks or a commit fail, report the blocker rather than claiming the change is complete.
