# Fe FCC installed assessment — consolidated evidence

Start with [the standalone review](report.html), an unchanged copy of the report
reviewed before installation. Its “not installed” label describes the historical
preview; the selected fit was subsequently installed in LC-steels (`29db7dc`)
and the companion registry (`9a964b4`). The Bendick dataset exclusion is
ESPEI-datasets commit `8e09677`. No fitting, calibration, or installation was
repeated during consolidation.

The only active promoted fit is the **linear GD** fit that omits the additional
Cp observations at 1700, 1750, and 1807 K. [evidence.zip](evidence.zip) contains
the originals under their workspace-relative paths:

| Evidence | Path in the archive |
| --- | --- |
| Selected Cp candidate (and its own HTML and Markdown reports) | `librecalphad/libreCalphad/databases/LC-steels_validation/FE/fe-fcc-bendick-high-sensitivity-001/cp/` |
| Selected Gibbs fit, offsets, and corrected export | `librecalphad/libreCalphad/databases/LC-steels_validation/FE/fe-fcc-bendick-high-sensitivity-001/` |
| Verified implementation preview | `librecalphad/libreCalphad/databases/LC-steels_validation/FE/fe-fcc-linear-omit-high-preview-001/` |
| Final all-phase report and row-level evidence | `librecalphad/libreCalphad/databases/LC-steels_validation/FE/fe-fcc-linear-omit-high-preview-report-002/` |
| Fit history and incomplete attempts | Other original FCC run directories under `librecalphad/libreCalphad/databases/LC-steels_validation/FE/` |
| Upstream source-model handoff | `candidate-results/fe-fcc-energy-input-001/` |
| Installation receipt and before/after backups | `integration-results/fe-fcc-linear-omit-high-installation-001/` |

The 16 loose run directories in the Fe validation folder were consolidated
without changing their contents. The outside handoff and installation receipt
are included as copies; their original paths outside the Fe directory were
left alone. The five incomplete runs remain explicitly incomplete. Legacy
plots, shared fitting inputs, and work for other phases were not included in
the cleanup. The older tracked `fcc-candidate-review-3` is additionally
recoverable from Git before this cleanup.

## Verification and recovery

`evidence.zip` SHA-256: `3c7b7d0867dee41c9d8f73b86794e2641de3cca5b1549554aa076f5e21d23dbf`. `inventory.json` records each
archived file hash plus the original bundle manifests and the active lineage.
The originals were checked against their manifests; every archived file was
then hash-checked, and the archive was test-extracted to an empty workspace.

To inspect older runs or recover paths used by historical scripts and receipts,
extract into an **empty scratch directory**, not over the live checkout:

```sh
mkdir fe-fcc-recovered
unzip -q evidence.zip -d fe-fcc-recovered
```

The extraction recreates the original `librecalphad/`, `candidate-results/`,
and `integration-results/` directory layout for these artifacts. For historical
script replays, use the documented source/code revisions and trusted plugin and
dataset inputs; extraction does not itself run or install anything. Any read-only
inspection of the archived reports can be done without replaying those scripts.

Selected original manifest SHA-256 values:

| Role | SHA-256 |
| --- | --- |
| Cp | `0af530085f9f6d5b6963f70c2dc1dae8e29088711f032fc77a82e7accad54b8b` |
| Gibbs | `57138564cc5af06c562a4c7f8b4fe9a1a9f3f164176b2e167fb91694c9e8eae6` |
| Preview | `836008d70aca039d371f9e59dbdd8caffd0c13dd938dc381070c5c4b465eef58` |
| Final review | `e3c70f1e8ed74647b4e45549552cacdb94bd107e9f9c2cddde37da28b364f490` |
