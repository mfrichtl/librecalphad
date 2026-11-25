# Fe BCC energy checks before H/S calibration

- Uses fe-bcc-003 and the existing disposable fe-bcc-baseline-002. Units are per mole of Fe atoms; VA excluded.
- Calibration not determined by the supplied data: rank 1 of 2. Only absolute SM anchors an offset.
- For Hultgren GM, 15 of 16 rows match DH - T*SM to within 1.2 J/mol Fe; the 300 K row differs by 36.2 J/mol Fe.
- Baseline H(298.15 K) = -697.038525 J/mol Fe (as generated, not an accepted reference).
- Experimental Cp RMSE: fitted 3.335755, XML baseline 3.338101 J/(mol Fe K).
- Cp export exceptions: -2.27917 J/(mol Fe K) at the original exact Tc (XML rounding changes the branch), and -0.71149 at 1811 K (fitter/export branch conventions differ).
- Synthetic Cp targets are kept in the row file but excluded from the plots and experimental statistics.
- Select an independent fixed-reference H anchor or an explicit enthalpy-zero convention before a corrected trial.
- No H/S correction, corrected database, scientific acceptance, or live changes.
- Hultgren GM comparison uses G(T)-H(298.15 K) provisionally, not as an offset anchor.
- Same-phase DH and DS do not constrain either affine offset.
- No active BCC HM observations; do not infer an enthalpy zero from seed or plugin SER.
- Interphase/unsupported datasets were inventoried but not evaluated.
- Residual statistics are unweighted and descriptive, not calibration weights or uncertainties.

| Output | Compared / supplied | Bias | RMSE | Units |
|---|---:|---:|---:|---|
| CPM | 706 / 707 | -0.104976 | 3.3381 | J/(mol Fe K) |
| GM | 16 / 16 | 171665 | 193145 | J/mol Fe |
| SM | 16 / 16 | -173.649 | 173.649 | J/(mol Fe K) |
| DH | 100 / 100 | 367.713 | 481.05 | J/mol Fe |
| DS | 57 / 57 | 0.589016 | 0.654765 | J/(mol Fe K) |

![CPM.png](CPM.png)
![GM.png](GM.png)
![SM.png](SM.png)
![DH.png](DH.png)
![DS.png](DS.png)
![Cp_export_error.png](Cp_export_error.png)
