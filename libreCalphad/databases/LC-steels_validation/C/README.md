# Unary carbon assessment

Start with `GRAPHITE_A9`, the graphite reference phase at the nominal
assessment pressure of 101325 Pa. This is fit-only work: neither
`LC-steels-thermo.xml` nor the seed XML contains a graphite endmember to
use as a live comparator. Diamond, gas, and Fe–C endmembers are out of scope.

## Initial graphite Cp candidates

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
  The empirical symbolic candidate (`cp-002`, starting recipe in
  `C-params.json`) gave 0.0074 J/(mol C·K) in range and 0.0125 J/(mol C·K)
  against the comparison-only table extension. At 6000 K it predicts
  29.924 versus the tabulated 29.946 J/(mol C·K).

These results measure agreement with a smoothed table, not experimental
uncertainty or acceptance. The symbolic expression approaches zero with
a quadratic leading term; the table does not constrain the 0–100 K
shape or validate the true cryogenic asymptote. Before selecting H/S
anchors, review cryogenic measurements if that regime is needed, and
check whether the symbolic expression can be integrated and represented
faithfully in the LCRefState/native XML workflow. No Gibbs offsets
were fitted, and no database, registry, SER, or dataset files were changed.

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
