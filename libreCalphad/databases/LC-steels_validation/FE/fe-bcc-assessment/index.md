# Fe BCC installed assessment

Start with the [standalone all-phase review](report.html). This report is the
unchanged pre-installation preview: its status describes that historical
stage. The selected Fe BCC fit was installed in LC-steels (`54c5730`) and
the companion reference-state registry (`e17a1a9`). See the
[installation receipt](fe-bcc-004-installation-001/installation.json) for the authorized
scope and before/after hashes. The copy of the receipt here is unchanged.

| Evidence | Location |
| --- | --- |
| Installed Cp candidate and optimizer evidence | [`fe-bcc-003/`](fe-bcc-003/candidate.json) |
| Standalone Cp diagnostic report | [Cp report](cp-report/report.html) |
| Cp selection and benchmark provenance | [fe-bcc-003.selection.json](fe-bcc-003.selection.json) |
| Zero-offset baseline | [Baseline report](fe-bcc-baseline-002/report.html) |
| Pre-calibration experimental and export comparison | [Energy review](fe-bcc-energy-review-001/report.html) |
| Installed Gibbs candidate and H/S offsets | [Calibration report](fe-bcc-thermo-004/report.html) |
| Reviewed full-database preview and plots | [`fe-bcc-implementation-preview-004/`](fe-bcc-implementation-preview-004/preview-review.json) |

The installed Cp fit uses scaled Nelder–Mead and fixed Xiong `p=0.37`.
The Gibbs calibration sets `H_BCC(298.15 K)=0` and fits 16 equally weighted
absolute entropy rows. Hultgren Gibbs values were comparison-only.
The all-phase review includes the acknowledged inherited gas effect through
`GHSERFE`. The known near-melt Cp mismatch, exact magnetic-boundary XML
sensitivity, and unresolved reference mappings remain separate from
experimental residuals.

Only the installed Cp/Gibbs pair is active. The run directories and selection
record were moved without editing them; compatibility symlinks at the former
workspace paths keep historical receipts and scripts usable. Older candidates,
the previous context review, and the benchmark remain at their original paths.
The selected Cp HTML is copied from the existing report-only derivative;
its original manifest is retained alongside it. No fit, export, or installation
was repeated. `inventory.json` records original paths and hashes, including
external dependencies; `manifest.json` binds all files in this consolidation.
