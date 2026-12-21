# AGENTS.md

## General Instructions

- Keep generated fit plots, fitted parameters, and database outputs separate from source inputs. Review results before using them downstream, and do not commit generated results unless explicitly requested.
- Before using any source data to fit, calibrate, or check a database assessment, verify that each value has a validated JSON record in `ESPEI-datasets`. This includes evaluated reference values, spectroscopic inputs, digitized data, and comparison-only points. Reuse exact records, add missing ones with source, units, basis, conditions, and reference conventions, and cite the dataset files in the run provenance. Use clearly labeled, disabled records when ESPEI cannot fit the property or configuration. Keep generated predictions and numerical test grids in the run evidence; do not add runtime dataset discovery or a repository dependency to this package.
- When processing or auditing literature, follow the paper-to-dataset checklist in the `ESPEI-datasets` repository's `AGENTS.md`. Verify primary tables and figures, preserve raw transcriptions and uncertainty, audit citations and shared evidence, and validate both enabled and disabled records. In the same change, file useful primary and secondary leads in the companion repository's `source-data/future-sources/` checklist for each alloy or unary system they inform, even when no dataset is added. Record why the reference is useful and any known overlap or blocker. Summarize the top open sources after ingestion batches and at assessment handoffs. Enable eligible new records by default and document concrete reasons for holds. Source ingestion alone must not change existing record flags, an approved assessment's input selection, or an installed database.
- When ingesting a source, also extract and validate usable datasets it contains for other chemical systems in `ESPEI-datasets`, even if those systems are outside the active assessment. Record unresolved evidence and its blocker in the appropriate system checklist rather than treating all cross-system data as follow-up leads.
- In all figures comparing models with experiments, show fits and other model predictions (including baseline, corrected, and exported predictions) as lines, and show experimental data as unconnected points. Break lines at known discontinuities and gaps in prediction coverage. Use points for observation-level residuals and parity comparisons, and distinguish synthetic targets from experiments. Do not regenerate completed reports just to apply this convention.
- Include the exact selected fitting equation in every fitting report, in the report itself. Every fitting or model-review report must show the equations actually used for fitted, all-fixed, baseline, corrected, and exported curves where applicable. Define the symbols, units, applicable ranges, and fixed versus fitted parameters; give the objective and weights when used, and state when no optimization was performed. Do not rewrite completed reports to apply this requirement.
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

- For the finite Debye approximation use [debye_quadrature](docs/candidate-fitting.md#debye-quadrature): fit or fix only `theta` (K), keep `order` an explicit integer and preserve it through export. Use the same normalized Gauss–Jacobi rule for Cp and thermal Gibbs, including above the melt join. No lattice zero-point term or native `THETA`. Keep numerical `debye` separate and non-exportable. Check order sensitivity, cryogenic residuals and absolute H/S conventions before recommending an assessment.

- Before fitting Cp, document the physical basis for the chosen model and each contribution in the assessment's model-selection document. State what each term represents for the phase/endmember, what evidence supports it over the intended temperature range, and where it is only an approximation. A better residual or optimizer convergence is not a physical justification. Omit terms or models without a defensible physical basis by default; ask the user before proceeding if the rationale or applicability is ambiguous, or if using an unsupported term seems necessary.
- Use `libreCalphad.fitting` for candidate result contracts and `fit_heat_capacity_candidate` for fit-only Cp runs on caller-selected data; see `docs/candidate-fitting.md`. Fitting does not persist, export, or approve results. Use the separately invoked `save_candidate` for new-directory review bundles. Keep numerical fitting and acceptance/promotion separate. Importing the package must not load scientific engines/plugins; scientific dependencies load only when fitting/plotting is invoked, without ESPEI/plugin discovery.
- Save new candidate artifacts in separate run directories in the appropriate database validation folder, using the existing assessment subfolder where applicable (for example, the Fe validation folder in `librecalphad-databases`). Keep bundles separate from source inputs and do not commit generated results unless explicitly requested.
- Unless the user directs otherwise, retain the three most recent complete candidate bundles for each phase during active fitting, counted independently per ordered endmember, declared basis/reference context, and fit type (Cp and Gibbs energy). Count complete failed/non-converged candidates too; recency is not fit quality or acceptance. Rotate only after the new bundle is complete and verified, outside fitting/saving APIs. See `docs/candidate-fitting.md#candidate-artifact-retention` for chronology, dependency, and cleanup rules.
- Supply named fitted/fixed coefficients explicitly, not optimizer indices or legacy model instruction lists. Numerical validity covers only finite supplied coefficients/objective and nonempty finite predictions, not physical validity or thermodynamic parity. Preserve optimizer failure diagnostics; all-fixed evaluation is `not_optimized`, never optimizer convergence.
- Preserve nonfinite failed-fit numbers as explicit tags in strict-JSON snapshots. Provenance/configuration bounds must be explicitly encoded separately from numeric coefficients. Do not alter live FE scripts, assessment inputs, or companion registries when extending only the contract.
- The Cp adapter shares preparation/evaluation helpers with the legacy fitter. Preserve its numerical objective and optimizer settings. The sole Chen–Sundman `melt` recipe fits observations at or below a fixed join, then derives `A/B/C` against a finite liquid Cp anchor; it adds no synthetic targets. Record aligned objective rows and synthetic masks, original/returned configurations, caller-declared normalization, reported/recomputed objectives, and separate continuation residuals. Derive predictions from returned named values, not caches; keep caller metadata separate from generated evidence. Preserve historical bundles without replaying them under the new recipe.
- Symbolic Cp fitting/prediction/plotting binds actual expression symbols to named coefficients, never dictionary/free-symbol positional alignment or `symbols`/`variable_values` caches. Preserve prepared optimizer indices and masks; reject missing/malformed required coefficients and unsupported free `P` explicitly. The low-level positional helper remains compatibility-only. Gibbs/export helpers are a separate boundary: do not alter shared `identify_variables` to fix Cp or rewrite/refit historical bundles automatically. Retain independent formula-based binding tests across expression representations and fitted/fixed modes.
- Two-state Cp/Gibbs and native GD transfer share `_twostate` expression-named binding: the input is a Gibbs difference, not Cp. Bind actual symbols before canonicalizing T; accept finite scalar mappings or legacy named sequences, ignoring `symbols`/`variable_values` inventories. Preserve fit indices/bounds, equal-degeneracy formulas, unresolved symbolic-only energy compatibility, and the GD window. Keep Cp's legacy `nan_to_num` behavior until separately authorized; do not confuse finite coefficients with valid evaluations. Retain independent temperature-dependent G/H/S/Cp, fitting, plotting, and isolated unary/compound GD/XML coverage; no live regeneration or automatic refitting.
- Use `prepare_fixed_energy_models` for in-memory named Cp-to-energy preparation with an explicit `reset_offsets` choice, matching original definitions and preserving candidate status. Reset only present affine/cache terms; retain all named Cp coefficients, including derived melt coefficients. `evaluate_twostate_baseline` evaluates the equal-degeneracy two-state contribution only, deriving G/H/S/Cp from the Gibbs difference with positive finite temperatures and explicit failure for undefined/nonfinite predictions. Neither API assembles total phase Gibbs energy, enables unsupported trials/exports, infers basis/references, fits offsets, verifies input bundles, or writes artifacts. See `docs/energy-baselines.md`.
- Cp optimizer selection uses the explicit keyword `optimizer_backend="nelder-mead"` (unchanged default) or opt-in `"least-squares"`, never phase-name inference. Keep backend result normalization in the shared runner, preserve the legacy raw-result pair, and distinguish measured fitting `model_evaluations` from backend-reported `evaluations` and subsequent named-prediction review calls. Do not change defaults, objectives, scaling, or live assessment drivers when extending only this boundary.
- Explicit Cp `parameter_scales` must name every effective fitted coefficient with a positive finite scale, never optimizer indices or phase-derived guesses. Keep `None` unscaled, reject fixed/unknown/missing names and unrepresentable coordinate transforms, preserve physical-unit returned coefficients/simplexes, and record named physical/optimizer evidence with tagged infinite bounds. Reuse aligned residual helpers without epsilon denominators or finite penalties for zero constraints; unavailable residual rows must not be silently dropped. Opt-in scaling may change trajectories/stopping behavior, not the scientific objective or acceptance.
- The optional Cp least-squares backend uses bounded TRF/linear loss with explicit recorded settings and the unchanged prepared rows. Report the legacy norm separately from native half-squared cost/residuals; retain solver-coordinate optimality and reported counts without inferring iterations. Count finite-difference model calls. Reject invalid initial/bounds or nonfinite/zero-constraint trial and probe evaluations, with no penalties, dropped rows, or automatic fallback. All-fixed runs retain scalar evaluation; unsuccessful/nonfinite returned results retain candidate diagnostics. Keep returned x/Jacobian/cost-gradient coordinates consistent under named scaling, and preserve native cost/residual semantics in legacy least-squares results. No default changes or performance/acceptance claims before reviewed benchmarking.
- Use `benchmark_heat_capacity_fits` for caller-selected paired unscaled/scaled Nelder–Mead and scaled TRF experiments; see `docs/heat-capacity-benchmarks.md`. Require matched definitions/fixed values/effective bounds/prepared rows across declared starts, and recheck returned model/basis/objective evidence. Preserve known errors without retries or invented call counts; detached checkpoint callbacks run outside adapter timing. Keep actual calls, unequal backend budgets, serial within-process repeatability, and adapter wall-time scope explicit. Save real source/code/hash evidence and standalone HTML outside inputs; do not commit generated experiments, infer normalization/composition handling, choose defaults, or promote candidates automatically.
- Use `build_fit_diagnostics` for descriptive in-sample Cp review, separating experimental and synthetic scopes, zero constraints, missing/partial coverage, reference/temperature contributions, and explicit-bound flags. Do not infer backend-default bounds, statistical uncertainty, validation, or acceptance. Save plots from supplied rows only; unavailable evidence gets explicit placeholders. `save_candidate` refuses existing destinations and requires an existing parent. A complete bundle requires `manifest.json` and no `.incomplete` marker; failures preserve partial evidence without overwriting/deleting it. Do not commit generated review bundles unless explicitly requested.
- New Cp candidate bundles include both `report.md` and standalone `report.html`; HTML escapes dynamic text, embeds all three saved PNGs, and uses no JavaScript or remote assets. Hash both reports and PNGs in the manifest. Preserve completed older bundles: produce any requested HTML conversion in a new report-only derivative with verified source hashes and unchanged copied Markdown/PNGs, not by appending files, refitting, or rewriting historical manifests. Report-format changes do not change candidate status, retention, or promotion authority.

## Repository boundary

- Keep this package independent of the database repository and its test tree.
  Numerical models, expression builders, and fitting tests use explicit inputs.
  The `librecalphad-databases` repository owns live files, assessment drivers,
  native/registry writes, generation, integration, and their tests.
- Use `float(pycalphad.variables.R)` for thermodynamic calculations and
  model-derived prefactors, not a separate CODATA value. Keep scientific
  imports deferred at the package/fitting boundary. Do not rescale explicit
  caller coefficients or rewrite historical artifacts and installed references.
- New Xiong fits use Eq. 13 as corrected in pycalphad #752: the low-branch
  `tau**21` term is inside `0.63570895*(1/p-1)` and non-positive `beta`
  contributes zero. Keep Cp and numeric/symbolic G/H/S consistent, preserve
  the ground-state reference and exact low-branch boundary, and record the
  convention in candidate provenance. No legacy fit switch, automatic refit,
  or change to installed magnetic parameters is implied.
- `librecalphad-refstates` imports `create_espei_custom_refstate_stable` from
  `libreCalphad.models.energy`. Preserve that import and its named coefficient,
  mask, native/Debye, and explicit infinite-bound conventions; see
  [Gibbs expression helpers](docs/unary-reference-state-export.md).
- The martensite-start model remains here. Its assessment CLI requires a caller-
  selected database path; its prediction API accepts a supplied Database.

## Python Guidelines

- Use idiomatic Python and keep compatibility with the project's configured Python version.
- Prefer type hints for new or modified public functions when consistent with nearby code.
- Use descriptive names and keep functions small and single-purpose.
- Raise specific exceptions with actionable error messages.
- Do not use mutable objects as default argument values.
- Avoid broad exception handling unless errors are intentionally being handled or re-raised with context.

## Testing Guidelines

- Do not run LibreCalphad repository tests for work limited to data ingestion
  in `ESPEI-datasets`. Validate the records in that independent repository
  using its own workflow.
- Create or update appropriate unit tests for each code change.
- Tests should cover the requested behavior and relevant error cases.
- Review affected tests whenever a workflow or API changes. Remove tests, fixtures, and one-off plans for explicitly retired behavior; consolidate genuinely duplicate coverage and update documentation/links in the same change. Record the retirement reason or the retained replacement coverage in the change summary.
- Prefer tests of supported behavior, executable examples, and working documentation links over exact prose, historical migration wording, or one-off assessment layouts. Do not add a regression merely to freeze a temporary workflow detail.
- Do not retain tests or fixtures that only exercise old fitting routines no longer used or supported. Keep coverage for scientific behavior, safety checks, and compatibility APIs that are still supported; move any needed regression to the supported path rather than retaining a retired driver to run it. Age, runtime, or a newer passing integration test alone does not establish that a routine is unused.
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

- As the primary agent, delegate applicable work by default without waiting for
  an explicit request: use `local-explorer` for codebase exploration,
  `local-coder` for implementation and bug fixes, `local-tester` for testing
  and failure investigation (running tests and analyzing their results),
  `local-debugger` for reproducing issues and isolating scoped root causes,
  `local-reviewer` for reviewing diffs for correctness, regressions, and
  missing coverage, and `local-docs` for documentation. These agents use
  `ollama/qwen3.8:27b-64k`. If the relevant agent or model is unavailable,
  do the work directly. Give each subagent a clear scope and enough context;
  subagents do their assigned work directly and report back. The primary
  agent reviews and integrates the results and makes any required commits.
- After each completed change to this repository, create a git commit containing that change before reporting completion. If a request involves multiple related edits, commit them together once they have been verified.
- Before committing, inspect `git status`, `git diff`, and recent commits. Stage only files belonging to the change; leave unrelated or pre-existing work untouched.
- Run checks appropriate to the change and use a concise commit message consistent with repository history. If checks or a commit fail, report the blocker rather than claiming the change is complete.
