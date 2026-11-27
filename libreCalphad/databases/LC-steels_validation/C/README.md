# Unary carbon assessment

## Installed graphite reference

The approved 4000 K crossover is installed for pure `GRAPHITE_A9` in
[`LC-steels-thermo.xml`](../../LC-steels-thermo.xml) and the companion
LCRefState registry (revision `7ff0ca5`). The assessment is per mole of C
at a nominal 101325 Pa, with no site-ratio conversion or pressure model.
The installed pair is
`graphite-cp-crossover-001/ts-4000` and `graphite-gibbs-002`. The five
Einstein weights remain fixed at the normalized Bigdeli values. The fitted
temperatures and the coefficients of \(aT+bT^4/[1+(T/4000\,\mathrm K)^4]\)
are in the companion `LCRefstates.json` graphite entry (`C`, with
`C-GRAPHITE_A9: "GHSERCC"`). Only the `GHSERCC` expression changed in
the live XML; the `GGRAC` alias, unary `G` record, and absence of native
`THETA` are unchanged, as is the separate `LC-steels-input.xml` seed.
The XML temperature window remains 0–10000 K; use analytic positive-side
limits instead of evaluating the native expression at exactly 0 K.
This graphite installation does not assess carbon gas, carbon phase equilibria,
or Fe–C alloys. The separate diamond installation is described below.

The calibration shifts H and G by −1051.9904805591832 J/mol C with no
entropy shift, so \(H(298.15\,\mathrm K)=0\) and \(S(0^+)=0\).
The new model gives \(H(298.15\,\mathrm K)-H(0^+)=1051.9904805591832\) J/mol C
and \(S(298.15\,\mathrm K)=5.721944206573336\) J/(mol C·K). The XML and
`LCSERparams.json` deliberately retain the earlier carbon SER metadata
instead: mass 12.011 g/mol C, `H298` = 1052.6633126530219 J/mol C, and
`S298` = 5.721232611440682 J/(mol C·K). These values are not additional offsets.

The fit uses 141 positive-temperature rows from DeSorbo–Tyler, Worthing
(including the separate Weber series), McDonald Table II, and Cezairliyan–Righini,
plus the tabulated exact 0 K constraint, with no synthetic targets. Positive
JANAF and NBS Cp and DeSorbo–Tyler Table II Cp were comparison-only. The
3000, 4000, and 5000 K crossover trials fit the same rows. The 4000 K choice
retains a 1500–3000 K Cp RMSE of 0.6565 J/(mol C·K) and lowers the JANAF
3100–6000 K RMSE from 3.257 (undamped `graphite-cp-006`) to 0.083 J/(mol C·K).
At 6000 K it predicts 29.853 versus JANAF's 29.946 J/(mol C·K). This is
agreement with a tabulated extension, not independent validation or evidence
for a physical crossover temperature.

On the shared enthalpy reference, measured McDonald Table I RMSE was
50.1 J/mol C for the previous installed fit, 147.2 for the undamped refit,
and 145.6 for the installed crossover. Most of the change came from
refitting Cp, not from damping or resetting the enthalpy zero. Cox/CODATA
enthalpies were comparison-only, not calibration anchors.

Fresh ESPEI/LCRefState matched live graphite G/H/S/Cp on 816 positive probes
to XML precision, with Cp within \(4.1\times10^{-14}\) J/(mol C·K) of the
selected fit on its positive rows. No unselected records consume the
graphite symbols. All checked Fe predictions were unchanged on 805
temperatures per phase (liquid Cp at 1 K was excluded as nonfinite). The
1184 K and 1665 K FCC–BCC crossings, 1809 K fusion, and 3133.345 K
vaporization were preserved.

### Graphite evidence archives

The local, untracked `graphite-crossover-installed-fit.tar.xz` keeps the
selected Cp and Gibbs pair with the pre-calibration and detached implementation
reviews, installation receipt, and frozen undamped and crossover comparisons.
The comparison candidates are retained together as provenance, not as
additional installed pairs. `archive-index.json` lists the 206 verified
evidence files and their hashes. The loose run folders were removed after
verification; the incomplete attempt was saved separately in the local
`graphite-cleanup-002/graphite-crossover-incomplete.tar.xz` recovery archive
outside the checkout.
The archive's SHA-256 is
`acb7500872c17660068417b97e684e84d247ccb88e01c2818bece4e889477332`.
To open the implementation report (including the McDonald enthalpy detail)
without extracting the whole archive:

```sh
c=libreCalphad/databases/LC-steels_validation/C
archive="$c/graphite-crossover-installed-fit.tar.xz"
scratch=$(mktemp -d)
tar -tJf "$archive"
tar -xOJf "$archive" graphite-implementation-004/report.html > "$scratch/graphite-report.html"
tar -xOJf "$archive" graphite-installation-002/live-verification.json
```

The unchanged `graphite-installed-fit.tar.xz` is the historical archive
for the preceding `graphite-cp-005` / `graphite-gibbs-001` installation.
It also supplies the frozen JANAF C-002 source used by the crossover baseline
replay. To replay the selected crossover and its enthalpy calibration from
the new archive, use fresh output directories:

```sh
current="$scratch/crossover"
mkdir "$current"
tar -xJf "$archive" -C "$current"
MPLBACKEND=Agg PYTHONPATH=. python3 -B "$current/graphite-cp-crossover-001/run.py" \
  --inputs "$current/graphite-cp-crossover-001/inputs" \
  --output-dir "$scratch/replay-crossover"
MPLBACKEND=Agg PYTHONPATH=. python3 -B "$current/graphite-gibbs-002/run.py" \
  calibrate --source "$current/graphite-energy-crossover-002" \
  --out "$scratch/replay-graphite-gibbs" --trusted-inputs
```

Two local replays reproduced the selected Cp predictions within
\(2.6\times10^{-6}\) J/(mol C·K) on the tabulated fit and comparison rows and
reproduced the enthalpy calibration exactly.

## Installed diamond reference

The approved pair `diamond-cp-003` / `diamond-gibbs-001` is installed for
pure `DIAMOND_A4` at nominal 101325 Pa, per mole of C. The live XML adds
one C-only sublattice of ratio 1, a single order-zero `G` referencing `GDIAC`,
and no native terms or phase hints. The companion registry adds only
`C-DIAMOND_A4`, using the
[analytic acoustic–Einstein registry term](../../../../docs/unary-reference-state-export.md#acousticeinstein-registry-term).
The stable graphite reference, all SER entries, and the input XML seed
are unchanged.

The Cp fit used 54 points from Corruccini–Gniewek, Victor Table II,
Weber/Worthing, and Wagman, from 10 to 1100 K. Pankratz was reserved for
comparison (it cites Victor for Cp); its unverified 1200 K entry was excluded.
The fit RMSE was 0.1768 J/(mol C·K). Corruccini’s separate `DH` column is
disabled because its printed increments are inconsistent with its Cp
(`ESPEI-datasets` revision `5301bff`); the Cp points remain in use.
Victor Table I `DH` is relative to 273.15 K, while Table II and Wagman `DH`
are relative to 0 K. None of those increments was used as an energy anchor.

The only calibration anchor was Wagman’s graphite → diamond formation
enthalpy, +1896.6072 J/mol C at 298.15 K. The installed model adds
\(\Delta H=+1376.4411025409302\) J/mol C and no entropy offset, keeping
\(S_\mathrm{diamond}(0^+)=0\). The room-temperature formation Gibbs energy
is +2903.4484 J/mol C, 3.94 J/mol C above Wagman’s comparison value.

Fresh, staged ESPEI/LCRefState generation and full-database XML reload
matched the calibrated diamond G/H/S/Cp on 326 probes in the fit range;
the maximum Cp difference was \(5.0\times10^{-14}\) J/(mol C·K).
All existing XML content was preserved, there were no shared-symbol
consumers, and graphite and Fe property checks and all four Fe transition
temperatures were unchanged. The XML interval is `[0, 10000)` K; use
analytic limits at exactly 0 K. The interval does not establish high-
temperature, pressure-dependent, or alloy validity.

### Diamond evidence archive

The tracked [diamond-installed-fit.tar.xz](diamond-installed-fit.tar.xz)
contains the selected Cp and Gibbs pair, the fixed-Cp baseline
(`diamond-energy-baseline-005`), the scoped implementation
(`diamond-implementation-001`), and the installation report and receipt
(`diamond-installation-001`). The archive preserves the original bundle
files and their manifests; `archive-index.json` lists all 111 evidence files
with their SHA-256 hashes. The loose bundles and four incomplete baseline
attempts were removed from the checkout. The separate local recovery archive
of superseded Cp fits was not changed.

To open the standalone installation report without unpacking the bundles:

```sh
c=libreCalphad/databases/LC-steels_validation/C
archive="$c/diamond-installed-fit.tar.xz"
diamond_scratch=$(mktemp -d)
tar -tJf "$archive"
tar -xOJf "$archive" diamond-installation-001/report.html > "$diamond_scratch/diamond-report.html"
tar -xOJf "$archive" diamond-implementation-001/verification.json
```

The report combines installation checks with the calibration figures and
residuals. The archive SHA-256 is
`37af35ecce6d8353f2f002577f9650472aedec7716a3812ad2b0959024d318db`.

To run the fit-only driver on caller-selected active data, use a new output
directory and choose `--model debye` for the single-Debye comparison:

```sh
c=libreCalphad/databases/LC-steels_validation/C
datasets=../ESPEI-datasets/datasets/1-unary/C/non-equilibrium-thermochemical/DIAMOND_A4
MPLBACKEND=Agg python3 -B "$c/C-fit-diamond.py" \
  --datasets "$datasets" --model acoustic-einstein --output-dir "$c/diamond-cp-example"
```

Both models use bounded, scaled TRF and pointwise relative Cp residuals.
The driver reads only active unary `DIAMOND_A4` CPM rows at nominal 101325 Pa
and does not convert the per-mole-C values, add synthetic targets, or fit DH.
For an exact installed-fit replay, supply only the four Cp sources named in
the candidate provenance; passing the whole phase directory can include
other active rows such as the Pankratz comparison table.
The acoustic–Einstein recipe has a \(T^3\) low-temperature limit, two
Einstein modes, and an empirical term that is quartic at low temperatures
and grows linearly at high temperatures. Each standalone `report.html`
shows the in-sample predictions, residuals, and parity, not validation
of extrapolation.

## Historical graphite replays

For the superseded graphite runs below, extract the earlier archive separately:

```sh
bundle="$scratch/bundles"
mkdir "$bundle"
tar -xJf "$c/graphite-installed-fit.tar.xz" -C "$bundle"
```

Run replay commands from the repository root (the tracked driver and source
inputs stay in `C/`). If necessary, to use the original recorded locations for
lineage checks, extract at the original `C/` path only when the run directories
do not already exist.

### Previous installed Cp fit: fixed Einstein weights

Open `graphite-cp-005/report.html` for the fit and residuals. This candidate
retains all five normalized Bigdeli weights exactly as in `cp-003` and
refits the five temperatures and the coefficients of \(aT+bT^4\).
The previous JANAF-only fixed-weight run remains the comparator, not
the selected working fit.

The fit adds ten 15–90 K Cp values from Corruccini and Gniewek,
[NBS Monograph 21](https://nvlpubs.nist.gov/nistpubs/Legacy/MONO/nbsmonograph21.pdf),
Table 4, printed p. 16. `graphite-nbs21-cp.csv` transcribes the graphite
Cp column in J/(g·K); the fit uses 12.011 g/mol C to convert to
J/(mol C·K). The NBS table is a smoothed compilation based on Keesom
and Pearlman (1955) and DeSorbo and Tyler (1953), not a set of raw
measurements. There is no assumption of independence from JANAF.
To avoid adding overlapping temperature coverage to the objective,
NBS rows at 100–300 K are comparison only. Its 1–10 K rows are also
comparison only, to inspect the lowest-temperature extrapolation
without giving the smallest values dominant relative-residual weight.
All original JANAF fit rows and the 0 K constraint are unchanged.

The new temperatures are 69.65, 190.15, 449.87, 943.60 and 1956.02 K,
all interior to the original bounds. The 15–90 K NBS RMSE drops from
0.0621 to 0.00595 J/(mol C·K) relative to `cp-003`, while the JANAF
100–3000 K RMSE changes from 0.0274 to 0.0277. Cp at 6000 K is still
36.400 versus 29.946 J/(mol C·K) in JANAF. Below 15 K, the linear
contribution still dominates as \(T\to0\); the comparison does not
establish a physical cryogenic limit. This section describes the original
Cp-only experiment; the accepted reference and installation are documented above.

Replay with `MPLBACKEND=Agg python3 -B "$bundle/graphite-cp-005/run.py" --output-dir "$scratch/cp-005"`.
Bundle hashes and report links were verified; replay changed Cp by at most \(1.3\times10^{-5}\)
J/(mol C·K) across all tabulated comparison and fit rows.

### Pre-calibration energy review for the previous fit

Open the generated, standalone `graphite-energy-baseline-003/report.html`.
The graphite-only LCRefState export uses the five modes in
[`weighted_einstein`](../../../../docs/unary-reference-state-export.md#weighted-einstein-registry-term)
with the frozen \(aT+bT^4\) Cp terms. It generates `GHSERCC` and `GGRAC`
through ESPEI, with no native `THETA`, zero-point energy, or fitted affine
offsets. Positive-temperature Cp differs from the saved fit by at most
\(1.8\times10^{-14}\) J/(mol C·K) on the original fit rows. The report
separates observed table discrepancies from XML and analytic export parity,
including the XML lower-bound change at exactly 0 K.

- NBS `DH` is compared with same-phase \(H(T)-H(0^+)\). The RMSE is
  0.061 J/mol C at 15–90 K and 1.70 J/mol C at 100–300 K. These increments
  cannot constrain an affine offset.
- JANAF and Cox H/G are compared after subtracting the model’s own
  \(H(298.15\,\mathrm K)\) from its raw H/G for reporting only. JANAF
  through 3000 K gives H RMSE 7.84 J/mol C and absolute S RMSE
  0.0224 J/(mol C·K). The report retains Cox and above-3000-K discrepancies
  separately; they are not calibration rows.
- The thermal baseline gives \(H(298.15\,\mathrm K)=1052.66331\) J/mol C
  with \(H(0^+)=0\), and \(S(298.15\,\mathrm K)=5.72123261\) J/(mol C·K).
  Setting the room-temperature enthalpy zero and matching JANAF's
  5.740 J/(mol C·K) would require an entropy shift that would also change
  \(S(0^+)\). No calibration convention, SER record, full-database export,
  or live change is established by this baseline.

Replay with explicit paths from the repository root:

```sh
c=libreCalphad/databases/LC-steels_validation/C
MPLBACKEND=Agg python3 -B "$c/C-review-graphite.py" \
  --cp-candidate "$bundle/graphite-cp-005" \
  --datasets ../ESPEI-datasets/datasets/1-unary/C/non-equilibrium-thermochemical/GRAPHITE_A9 \
  --refstates "$bundle/graphite-energy-baseline-003/inputs" \
  --output-dir "$scratch/graphite-energy-baseline" --trusted-inputs
```

The archived inputs supply the pre-installation registry and trusted plugin
code. Use them instead of the live companion registry, which now contains
graphite. No source inputs or companion checkout are changed.

### Enthalpy-reference calibration for the previous fit

Open `graphite-gibbs-001/report.html` for the calibrated unary candidate.
The selected convention sets \(H(298.15\,\mathrm K)=0\) and preserves
\(S(0^+)=0\). The exact affine correction is
\(\Delta H=-1052.6633126530219\) J/mol C and \(\Delta S=0\).
S at 298.15 K remains 5.72123261 J/(mol C·K), 0.01876739 below JANAF.
NBS increments and the referenced H/G comparisons do not constrain the
enthalpy zero and are unchanged by this correction. Cp and S are unchanged
on all 1,233 positive-temperature probes before and after calibration.
The selected zero does not determine the separate carbon SER metadata.

To replay the separate, enthalpy-only calculation from the verified baseline:

```sh
c=libreCalphad/databases/LC-steels_validation/C
MPLBACKEND=Agg python3 -B "$c/C-review-graphite.py" \
  --calibrate-enthalpy-reference "$bundle/graphite-energy-baseline-003" \
  --output-dir "$scratch/graphite-gibbs" --trusted-inputs
```

The calibrated trial is graphite-only. The full-database implementation
and separate SER decision are recorded above; no diamond, gas, or alloy
comparison was used to calibrate graphite.

### Five-Einstein graphite Cp trials

Open the local standalone report at `graphite-five-einstein-001/report.html`.
It compares the published curve with two refits, and includes oscillator
parameters, residuals, and separate low-, fit-, and high-temperature views.
The starting recipe in `graphite-five-einstein.json` transcribes
[Bigdeli, Chen and Selleby (2018), Table 2](https://doi.org/10.1007/s11669-018-0679-3):
65, 193, 448, 947 and 1953 K, with their reported weights. Applying
\(C_p=-T\,\partial^2G/\partial T^2\) to the paper's additional \(T^2\)
and \(T^5\) Gibbs terms gives \(aT+bT^4\) in Cp.

Both refits use the same JANAF rows and objective as the initial trials
below. They optimize five positive temperatures and both nonharmonic
coefficients. `cp-003` fixes the paper's weights after normalizing them
to sum to one; `cp-004` also fits the weight ratios, with the same
normalization. This preserves the harmonic \(3R\) limit. The fitted
oscillators are effective modes, not individually measured frequencies.
The temperature bands keep the labels ordered; they are not uncertainty
intervals. The original paper's curve is evaluated as printed, without
renormalizing its rounded weights.

| Model | RMSE, 100–3000 K | RMSE, 3100–6000 K | Cp at 6000 K |
| --- | ---: | ---: | ---: |
| Published Bigdeli curve | 0.0613 | 3.305 | 37.174 |
| `cp-003`, fixed weights | 0.0274 | 3.145 | 36.923 |
| `cp-004`, free weights | 0.0280 | 3.284 | 37.223 |

Cp and RMSE are in J/(mol C·K). The high-temperature points are
comparison-only and from the same table; JANAF Cp at 6000 K is 29.946.
The refitted \(T^4\) contribution still drives a high-temperature overshoot.
In the fixed-weight run the lowest temperature is near its 20 K lower
bound. In the free-weight run at least one oscillator carries negligible
weight. There are no positive fit data below 100 K, so the small errors
on fitted rows do not establish a cryogenic curve. Obtain traceable
cryogenic Cp rows before selecting weights or low-mode temperatures.

The weighted oscillators are represented by their analytic Cp formula in
the existing fitting adapter; this does not make them an empirical
rational fit or an export using the existing single-`THETA` path.
There is no Gibbs calibration, export, or live change. The earlier
rational Cp model is historical only, not a proposed physical model.
Its original comparison bundle and single-Einstein control are retained
together to preserve the existing report and manifest.

Replay from frozen inputs in a fresh directory:

```sh
run="$bundle/graphite-five-einstein-001"
MPLBACKEND=Agg python3 -B "$run/run.py" \
  --inputs "$run/inputs" --output-dir "$scratch/graphite-five-einstein-replay"
```

The published curve replayed exactly. On the positive fit rows, replay
changed Cp by at most \(1.1\times10^{-7}\) for fixed weights and
\(3.6\times10^{-4}\) J/(mol C·K) for free weights. The free-weight
parameters and sub-100 K extrapolation changed more than the fit
predictions, further evidence that these rows do not identify the modes.

### Initial graphite Cp candidates

The combined, standalone report is `graphite-cp-initial-001/report.html`
(local, generated). It shows both curves, row-level residuals, and fit
metrics. The run also contains the candidate reports, frozen inputs,
row CSV, replay driver, and manifests.

- **Source:** the Chase (1998) graphite Cp dataset in ESPEI-datasets matches the
  [JANAF C-002](https://janaf.nist.gov/tables/C-002.html) temperature/Cp
  pairs exactly. Cp is per mole of C atoms, with no pressure or unit conversion.
  The source table is at 1 bar.
- **Fit coverage:** all 34 positive rows from 100 through 3000 K, plus the
  tabulated exact 0 K constraint. No synthetic targets or uncertainty weights.
  The 30 rows from 3100 to 6000 K are comparison only. They are an extension
  of the same recommended table, not independent measurements. The 3000 K
  cutoff follows the measurement coverage discussed in [Day (2012),
  Figure A2](https://doi.org/10.2138/am.2011.3763); it is not a phase boundary.
- **Results:** both scaled least-squares fits converged. The single
  Einstein control (`cp-001`) gave in-range RMSE 1.366 J/(mol C·K).
  The historical empirical symbolic candidate (`cp-002`, starting recipe in
  `C-params.json`) gave 0.0074 J/(mol C·K) in range and 0.0125 J/(mol C·K)
  against the comparison-only table extension. At 6000 K it predicts
  29.924 versus the tabulated 29.946 J/(mol C·K).

These results measure agreement with a smoothed table, not experimental
uncertainty or acceptance. The low residual of the empirical candidate
does not establish a physical vibrational model. This initial bundle
did not fit Gibbs offsets or change any live inputs.

### Replay the initial Cp candidates

Use the recorded software versions and a fresh scratch destination:

```sh
run="$bundle/graphite-cp-initial-001"
MPLBACKEND=Agg python3 -B "$run/run.py" \
  --inputs "$run/inputs" --output-dir "$scratch/graphite-cp-replay"
```

The Einstein control replayed exactly. In a fresh process the symbolic
solver took a slightly different path; the resulting Cp predictions
agreed within \(1.1\times10^{-6}\) J/(mol C·K) on fitted rows and
\(4.6\times10^{-5}\) across the full tabulated range. The completed
original bundle and its hashes remain unchanged.
