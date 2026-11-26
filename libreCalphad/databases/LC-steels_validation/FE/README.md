# Fe heat-capacity fitting

Save new Fe Cp and Gibbs-energy candidate bundles in separate run directories
under this Fe validation folder. By default, keep the three most recent complete
bundles per phase and fit type; see the shared
[candidate retention policy](../../../../docs/candidate-fitting.md#candidate-artifact-retention)
for overrides, promotion, and dependencies.

## Installed Fe evidence archives

Each Git-tracked archive preserves the selected Cp/Gibbs pair, its supporting
evidence, and the original standalone review and installation receipt.
Superseded and incomplete runs are not retained in these archives. The
following paths are relative to the root of each archive:

| Phase | Archive | Standalone review |
| --- | --- | --- |
| BCC | [`fe-bcc-installed-fit.tar.xz`](fe-bcc-installed-fit.tar.xz) | `fe-bcc-assessment/report.html` |
| FCC | [`fe-fcc-installed-fit.tar.xz`](fe-fcc-installed-fit.tar.xz) | `fe-fcc-assessment/report.html` |
| Liquid | [`fe-liquid-installed-fit.tar.xz`](fe-liquid-installed-fit.tar.xz) | `fe-liquid/gibbs-001/report.html` |
| Gas | [`fe-gas-installed-fit.tar.xz`](fe-gas-installed-fit.tar.xz) | `fe-gas/implementation-report-001/report.html` |

From the repository root, list an archive, extract its standalone review, or
unpack all members into a fresh directory. For example, for BCC:

```sh
fe=libreCalphad/databases/LC-steels_validation/FE
archive="$fe/fe-bcc-installed-fit.tar.xz"
scratch=$(mktemp -d)
tar -tJf "$archive"
tar -xOJf "$archive" fe-bcc-assessment/report.html > "$scratch/fe-bcc-report.html"
mkdir "$scratch/bundles"
tar -xJf "$archive" -C "$scratch/bundles"
```

Open the extracted HTML in a browser. The original reports and retained
manifests were not rewritten; historical labels and references describe
the stages as originally reviewed, not what is retained today.

- **BCC:** `fe-bcc-assessment/index.md` maps the selected pair and receipt;
  `inventory.json` records the old `candidate-results/` paths and external
  dependencies, which were not moved. For a replay that expects the old
  workspace layout, extract into `librecalphad/$fe` within a scratch
  workspace. Use the inventory's `compatibility_symlinks` map to recreate
  the `candidate-results/` aliases there. Existing local aliases in the
  live workspace do not resolve while the loose tree is archived.
- **FCC:** The selected fit, detached preview, final review, and installation
  receipt retain their workspace-relative paths. The retained members and
  selected manifest paths are listed in `fe-fcc-assessment/installed-evidence.json`.
  The selected fit still contains its frozen control manifests and comparison
  results, but the old control runs themselves are gone, so the original refit
  cannot be replayed from this archive alone.
- **Liquid:** `fe-liquid/installed-evidence.json` lists retained member hashes
  and the 17 omitted files from the failed native export. The original baseline
  manifest is preserved byte-for-byte under `fe-liquid/provenance/`, not
  presented as a complete baseline. The saved liquid Gibbs replay requires
  that complete original baseline and will not run from the pruned archive.
  The successful native export, installed Cp/Gibbs pair, reviews, and receipt
  are intact.
- **Gas:** To replay the installed candidate, use the extracted `fe-gas/`
  directory in place of the path in `fe-gas/index.md` and write outputs to a
  separate scratch directory. The index's superseded-run paths no longer
  exist, and the Fe recovery archive was removed.

## Installed FCC Fe assessment

The installed `FCC_A1` `FE:VA` fit is recorded in LC-steels commit `29db7dc`,
with the matching `FE-FCC_A1` registry entry in `librecalphad-refstates` commit
`9a964b4`. The basis is per mole of Fe atoms, excluding vacancies, with no
site-ratio conversion.

- **Cp data selection.** Exclude eleven Bendick (1982) Cp rows from 1184 through
  1665 K (inclusive), plus the three highest-temperature rows at 1700, 1750, and
  1807 K. All 14 original pairs are recorded in the source dataset's `comments`
  in ESPEI-datasets (`31c4cf9`, then `8e09677`). The other 26 Bendick rows,
  including the 0 K constraint, remain active. The Bendick interphase data and
  both Gibbs transition anchors were not removed. The first exclusion improved
  the match to retained Cp data and the non-anchor Orr Gibbs comparisons.
- **Cp model.** Use the selected bounded, scaled TRF fit, with seven free
  coefficients across the Einstein, symbolic, two-state, and melt terms. Keep
  the FCC Xiong parameters fixed (`p=0.25`, `beta=0.7`, `Tn=67 K`) and the
  fitted recipe's melt temperature at 1811 K. The selected fit converged in
  88 model evaluations, using 84 supplied rows (including the 0 K constraint)
  and 11 synthetic melt targets. The linear two-state Gibbs difference, `a+b*T`,
  stays solely in native `GD`. A bounded quadratic extension gave no meaningful
  gain when the other Cp terms and the synthetic targets were held fixed.
- **Gibbs calibration.** Freeze the Cp coefficients and fit only
  `ΔG = ΔH − TΔS`, using the two equally weighted Orr–Chipman
  `G_FCC − G_BCC = 0` anchors at 1184 and 1665 K and the installed BCC
  comparator. The zero-offset FCC model received `ΔH = −1875.2517 J/mol Fe` and
  `ΔS = +6.822982 J/(mol Fe·K)`. Other thermochemical rows were comparisons,
  not calibration targets. The reverse-transition enthalpy is scored at the
  supplied 1667 K pending source verification.
- **Trade-off and export.** Compared with the eleven-exclusion fit on the same
  55 stable-interval Cp rows, omitting the three hottest points lowered fitter
  Cp RMSE from 0.941 to 0.712 J/(mol Fe·K), but increased non-anchor Orr Gibbs
  RMSE from 39.7 to 61.1 J/mol Fe and worsened agreement with the three
  held-out points. The unchanged synthetic-target rule also raised four
  near-melt targets when the hottest retained observation changed.
  Fresh LCRefState generation and XML reload reproduced both crossings; BCC,
  liquid, and gas were unchanged on the 2,407-temperature unary validation grid.
  The installed FCC phase hint is `p=0.25`; the BCC hint (`p=0.37`), the input
  XML and SER metadata were left untouched. The fitter/XML Cp gap remains
  +0.71 J/(mol Fe·K) at 1811 K and +0.92 just above it (1811.001 K). This is
  separate from experimental residuals; it does not resolve melt continuity or
  establish alloy behavior.

See the FCC archive above for the standalone review against the LC-steels seed.
Its preview label describes the pre-installation review, not the current
installation status.

## BCC candidate-fit driver

The BCC archive above contains the standalone all-phase review, selected
pair, calibration reports, and installation receipt. Older BCC runs and the
benchmark were not moved.

From the repository root, with the package installed:

```sh
python3 libreCalphad/databases/LC-steels_validation/FE/FE-fit-bcc.py \
  --datasets /path/to/ESPEI-datasets/datasets \
  --models libreCalphad/databases/LC-steels_validation/FE/FE-params.json \
  --output-dir libreCalphad/databases/LC-steels_validation/FE/fe-bcc-001
```

All three paths are required. Relative paths use the current working directory;
there are no implicit YAML/package-resource inputs. The output directory must be
new, with an existing parent. This command selects active `BCC_A2`, `[FE, VA]`,
`CPM` dataset JSON and uses only the `BCC_A2` model configuration. If Xiong is
configured, `p` must already be fixed at `0.37`; conflicting inputs are rejected,
not silently changed. A missing magnetic/melt model is not inserted automatically.

The workflow is **select → fit candidate → save review bundle → stop**. Plots,
residuals, optimizer/fit-quality diagnostics, provenance, and a Markdown report go
only into the requested candidate directory. It does not update `FE-params.json`,
`_fitted_params.json`, `_fit_diagnostics.json`, existing plots, registries, SER data,
or databases. Inspect `report.md` even when the optimizer reports convergence.

New candidate bundles also contain `report.html`: a standalone version with the
same diagnostic scope and all three plots embedded. The BCC and FCC candidate
drivers print both report paths. Neither format implies scientific acceptance;
completed older bundles remain unchanged.

Exit status is 0 for converged or valid all-fixed candidates, 1 for saved
non-converged/invalid candidates, and 2 for input/operational errors. A failed save
can leave an explicitly incomplete directory; retry in a new directory.

The narrow JSON reader does not import ESPEI or discover reference plugins. It
validates one-pressure, one-manual-endmember `FE:VA` CPM arrays and converts numeric
fields to floats without unit/site-ratio normalization. The default measurement
basis is explicitly **as supplied, not independently verified**; override the
declaration with `--normalization-basis` when appropriate. For input contracts,
bundle contents, diagnostics/plot limitations, completion rules, and the staged
workflow, see the shared [candidate-fit guide](../../../../docs/candidate-fitting.md).

## BCC thermochemical export/review trial

Before fitting H/S offsets, follow the [combined pre-calibration review](../../../../docs/thermochemical-trials.md#combined-pre-calibration-review):
review fitted-versus-exported Cp and experimental comparisons together on one
disposable BCC baseline. Keep the measurements and export comparisons distinct
in the report. The command below is for the later calibration trial; it does
not stop for an intermediate review.

`FE-review-bcc.py` consumes a completed Cp candidate and explicit registry, SER,
plugin-source, seed, model, and dataset paths. It generates disposable baseline
and offset-corrected databases through LCRefState, fits H/S constants jointly from
all supported BCC GM/HM/SM observations, and evaluates DH/DS temperature increments
as offset-insensitive diagnostics. Experimental CPM/energy/entropy comparisons,
residuals/parity, Cp export fidelity, and XML round-trip evidence stay separate.
The review summary is `report.html`, with embedded plots for standalone offline
viewing; the bundle also retains the individual PNG files.

The command requires declared residual scales/reference conventions and a review
reason; a non-converged candidate needs explicit acknowledgment. It does not change
Cp coefficients, SER metadata, phase hints, live registries, or live databases.
The confirmed Fe assessment basis is per mole of Fe atoms: J/mol Fe for G and H,
and J/(mol Fe K) for S and Cp. VA is not counted, and no site-ratio conversion is
needed. See the [ESPEI-datasets units TODO](../../../../docs/thermochemical-trials.md#todo-add-units-and-conversions-for-espei-datasets)
for future source-unit metadata and conversions.

The current BCC tables contain DH rather than HM. GM, HM, and SM are intended
for comparison on a declared absolute reference, but verify the original table
quantity before using a row as an offset anchor. In particular, Hultgren's BCC
`GM` values numerically match `(H - H298.15) - T*S`; the output label alone does
not establish how to compare them with model G.

The intended convention for plain `DG`, `DH`, and `DS` in a single-phase
directory is a same-phase increment from 298.15 K. Verify the source before
applying that convention. In particular, [Orr and Chipman, Table I](https://escholarship.org/uc/item/54h8q7r6)
references **all** phases to α-Fe (BCC) at 298 K: the FCC `HM` values represent
`H_FCC(T) - H_BCC(298 K)`, and the FCC `DS` values represent
`S_FCC(T) - S_BCC(298 K)`, not `S_FCC(T) - S_FCC(298 K)`. A separately declared
comparison must use that BCC reference. The output label alone does not determine
offset sensitivity.

Phase-qualified interphase outputs such as `DG-BCC_A2-FCC_A1` compare phases at
the same temperature; verify the source direction. Orr and Chipman, Table III,
reports the FCC-to-BCC transition at 1665 K, but the corresponding `DH` dataset
lists 1667 K; retain and flag the discrepancy until checked against the final
publication. The current unary trial supports same-phase `DH` and `DS`, but not
`DG`, interphase differences, or single-phase tables referenced to another phase
at a fixed temperature.

For the complete invocation, output contract, and limitations, see the shared
[thermochemical trial guide](../../../../docs/thermochemical-trials.md).

After calibration, use one [all-phase energy review report](../../../../docs/endmember-implementation.md#combined-all-phase-energy-review)
for BCC, FCC, liquid, and gas. Include shared `GHSERFE` effects, all available
single-phase and interphase thermochemical comparisons, and their experimental
residuals. List missing or unmapped comparisons explicitly. This is a read-only
review, not another fit or implementation.

The separately authorized [implementation step](../../../../docs/endmember-implementation.md)
uses `plan_unary_trial_implementation` / `run_unary_trial_implementation` to place
the selected BCC stage in a full-database **review copy**. BCC Fe is an isolated
test case for an endmember-generic transfer API, not a live promotion command.
The historical non-converged candidate and known Cp/reference discrepancies still
require review; nothing in the staged trial grants installation approval.

## Liquid Fe assessment

In the liquid archive, start with `fe-liquid/index.md` or open
`fe-liquid/cp-001/report.html` for the initial Cp comparison. The first run
uses the `LIQUID` recipe in `FE-params.json`
with Xiong `p=0.25` fixed. It retains all 38 active unary liquid Fe Cp rows
on the per-mole-of-Fe basis, including those below 1811 K, and adds no
synthetic targets.

The [fit-only candidate workflow](../../../../docs/candidate-fitting.md)
saves the optimizer diagnostics and frozen inputs separately from the live
model. The initial Cp comparison uses the pre-installation XML (`p=0.28`),
not an export of the candidate.

The archived liquid energy review is at
`fe-liquid/energy-baseline-001/report.html`. It uses `p=0.25` only in a
disposable unary copy and checks native/LCRefState Cp parity before calibration.
The provisional affine fit in `fe-liquid/gibbs-001/report.html` holds Cp
and the installed BCC/FCC models fixed. Its anchors are the
[NIST-JANAF Fe melting rows](https://janaf.nist.gov/tables/Fe-007.html):
liquid–BCC Gibbs equality and a fusion enthalpy of 13.807 kJ/mol Fe at
1809 K. The 1811 K solid-model cutoff is unchanged and is not an additional
fit target.

The selected `cp-001` and `gibbs-001` pair is installed in
`LC-steels-thermo.xml`. The approved change replaces `GLIQFE` and native Fe
`GD`, sets the LIQUID phase hint to `p=0.25`, and updates only `FE-LIQUID`
in the companion registry. The two-state term stays solely in native `GD`.
`LC-steels-input.xml`, SER metadata, and other phases are unchanged.
Fresh ESPEI generation reproduced the 1809 K crossing and preserved the
FCC–BCC crossings at 1184 K and 1665 K. Boiling and alloy behavior were not
validated. The receipt and before/after copies are archived under
`fe-liquid/installation-001/`.

## Gas Fe assessment

The gas archive includes `fe-gas/index.md`, which lists the reports and replay
commands. The installed
pair is `cp-002` / `gibbs-002`. It uses all 31 active Hultgren1973 atomic Fe
GAS Cp rows at 298.15–3200 K, per mole of Fe atoms, with no synthetic
targets or magnetism. The fixed monatomic \(5R/2\) translational baseline
plus fitted polynomial and native two-state terms gives 0.117 J/(mol Fe·K)
in-sample RMSE, versus 0.688 for the superseded Einstein trial. The
installed model overshoots comparison-only JANAF Cp at 6000 K by
5.86 J/(mol Fe·K). The superseded trial and incomplete attempts were removed;
the installed review still records the comparison.

The combined pre-calibration report is `fe-gas/energy-baseline-002/report.html`.
It checks the monatomic zero-offset export in a disposable copy, compares
G/H/S shapes after removing affine reference terms, and keeps the
formation rows unmapped. The energy fit in
`fe-gas/gibbs-002/report.html` holds the monatomic `cp-002` coefficients
and installed LIQUID model fixed. It uses GAS−LIQUID Gibbs equality and
349.585 kJ/mol Fe vaporization enthalpy at 3133.345 K from
[JANAF Fe-003](https://janaf.nist.gov/tables/Fe-003.html). The fixed
assessment pressure is 101325 Pa; the JANAF 1 bar targets were used
without conversion. After the GAS-only affine correction, LIQUID is
lowest in Gibbs energy just below the target, and GAS is lowest just above.
BCC, FCC, LIQUID and their earlier crossings are unchanged. This is a
fixed-pressure fit, not a pressure-dependent boiling model.

`LC-steels-thermo.xml` installs `GGASFE` and the order-zero GAS Fe `G` and
`GD` records, without the obsolete GAS Fe `THETA`. The companion registry
adds only `FE-GAS`; the two-state term remains solely in native `GD`.
Fresh ESPEI verification reproduced 3133.345 K and 349.585 kJ/mol Fe,
and BCC, FCC, and LIQUID G/H/S/Cp were unchanged on 1,199 temperatures.
The seed XML, phase hints, and SER metadata were not changed.
Open `fe-gas/implementation-report-001/report.html` for the original
standalone fit and export review; the before/after bytes and live verification
are in `fe-gas/installation-001/`. The old combined `FE-fit-gas.py` was not used.

## Read-only export audit driver

`audit_export.py` remains the FE-specific wrapper for the reusable audit runner.
It supports explicitly selected BCC_A2, FCC_A1, LIQUID, and GAS FE endmembers,
registering the existing LCRefState model builder and complete alias mask.
It does not fit models or modify assessment inputs.

The example plan and maintained, human-readable usage instructions now live in
[examples/endmember_export_audit](../../../examples/endmember_export_audit/README.md).
Follow that guide for setup, CLI/Python usage, report interpretation, and current
limitations. Confirm the live FE seed, phase scope, bounds, and normalization
bases before using it on assessment data; the example is not an approved plan.

The former BCC-only draft tied to shared `_fitted_params.json` has been retired.
Start from the shared null-input example and explicitly select the reviewed model
artifact, registry, seed, scope, and conventions. `candidate.json` is a result
snapshot, not a drop-in fitted-model input for the audit runner; a separately
reviewed mapping is required. Candidate fitting does not update an audit plan or
automatically audit an assessment export.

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

To use numerical Debye fitting, supply a separate `--models` file for the BCC driver (or `--params` for the older helper) with the phase's lattice entry replaced by `"debye": {"theta": [250, [200, 400], "fit"]}`. Use `[300, "fix"]` to hold theta fixed, or omit the bounds to use `(1e-6, 2500)` K. Select only one of `einstein`, `holzapfel`, and `debye`; theta and any custom lower bound must be positive. Debye fits can be plotted and saved, but Gibbs reference-state generation and database parameter export are not implemented and explicitly reject these models. A Debye theta must not be substituted directly for pycalphad's Einstein theta.

Exact Debye Gibbs energy, enthalpy, and entropy are available numerically and as SymPy expressions through `libreCalphad.models.energy._debye_gibbs`, `_debye_enthalpy`, and `_debye_entropy`. These include zero-point energy `9R*theta/8` and use `S(0)=0`; enthalpy/entropy reference offsets must be added separately. Their integral expressions cannot be compiled by the current pycalphad/SymEngine backend, so these helpers do not enable database export. See the [energy expressions and usage](../../../../README.md#debye-gibbs-energy-enthalpy-and-entropy).

The fitting objective is the norm of the relative Cp residuals. An observed Cp of exactly zero is an exact constraint: a matching prediction contributes zero, while a nonzero prediction receives an infinite objective. Nonfinite observed or predicted values also receive an infinite objective rather than being ignored. No epsilon or weighting floor is added, so the relative residuals for nonzero observations are unchanged. Experimental values rounded to zero should not be treated as exact zero-Cp constraints.

For a phase with a `melt` model, the selected lattice (Einstein, Holzapfel, or numerical Debye) and magnetic contributions remain active above `T_melt`; the other solid contributions are replaced by the melt correction. When `liquid_Cp` is specified, the fit fixes the melt expression's `a` parameter to `liquid_Cp - 3R` when a lattice contribution is present, so the total heat capacity approaches `liquid_Cp`.

The generated custom Gibbs reference state retains pycalphad's Einstein and Xiong solid contributions above `T_melt` and matches Gibbs energy and entropy at the boundary.

The Xiong magnetic heat capacity follows `Cp = -T * d²G/dT²` for the Gibbs energy in equations (12)–(14) of Xiong et al. (2012), doi:10.1016/j.calphad.2012.07.002. Earlier versions included an extra `T/Tcrit` multiplier in the magnetic heat capacity. Fits made with that expression should be repeated against the experimental CPM datasets and reviewed before updating database parameters; existing fitted parameters and databases are not automatically changed.
