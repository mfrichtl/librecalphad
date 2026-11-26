# Unary carbon assessment

Start with `GRAPHITE_A9`, the graphite reference phase at the nominal
assessment pressure of 101325 Pa. This is fit-only work: neither
`LC-steels-thermo.xml` nor the seed XML contains a graphite endmember to
use as a live comparator. Diamond, gas, and Fe–C endmembers are out of scope.

## Five-Einstein graphite Cp trials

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
run=libreCalphad/databases/LC-steels_validation/C/graphite-five-einstein-001
scratch=$(mktemp -d)
MPLBACKEND=Agg python3 -B "$run/run.py" \
  --inputs "$run/inputs" --output-dir "$scratch/graphite-five-einstein-replay"
```

The published curve replayed exactly. On the positive fit rows, replay
changed Cp by at most \(1.1\times10^{-7}\) for fixed weights and
\(3.6\times10^{-4}\) J/(mol C·K) for free weights. The free-weight
parameters and sub-100 K extrapolation changed more than the fit
predictions, further evidence that these rows do not identify the modes.

## Historical initial graphite Cp candidates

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

## Replay

Use the recorded software versions and a fresh scratch destination:

```sh
run=libreCalphad/databases/LC-steels_validation/C/graphite-cp-initial-001
scratch=$(mktemp -d)
MPLBACKEND=Agg python3 -B "$run/run.py" \
  --inputs "$run/inputs" --output-dir "$scratch/graphite-cp-replay"
```

The Einstein control replayed exactly. In a fresh process the symbolic
solver took a slightly different path; the resulting Cp predictions
agreed within \(1.1\times10^{-6}\) J/(mol C·K) on fitted rows and
\(4.6\times10^{-5}\) across the full tabulated range. The completed
original bundle and its hashes remain unchanged.
