# Unapproved candidate-fit report

Candidate outcome: **not_converged**.
Numerically valid: **True**.
Bundle completion is not convergence, acceptance, or export approval.

Normalization declaration: Cp on the supplied FE-VA experimental measurement basis; no unit or site-ratio conversion applied; normalization not independently verified

## Optimizer

```json
{
  "performed": true,
  "success": false,
  "status": 2,
  "message": "Maximum number of iterations has been exceeded.",
  "method": "Nelder-Mead",
  "iterations": 1200,
  "evaluations": 3522
}
```

Reported objective: 0.48404
Recomputed objective from supplied rows: 0.48404

## Goodness of fit (unweighted, in-sample)

Errors are predicted minus observed. Relative statistics exclude zeros.
Missing/nonfinite residuals are excluded from metrics; inspect counts.

| Scope | Points | Usable errors | Bias | MAE | RMSE | Relative RMSE | Zero violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| experimental | 104 | 104 | -0.118413 | 1.2053 | 1.51098 | 0.0443203 | 0 |
| synthetic | 11 | 11 | -0.771309 | 1.74453 | 2.2732 | 0.0539136 | 0 |
| all_objective_rows | 115 | 115 | -0.180864 | 1.25688 | 1.59967 | 0.0453345 | 0 |

## Per-reference experimental residuals

See diagnostics.json for counts, metrics, and objective contributions.

- Anderson1962: n=7, relative RMSE=0.0160359, objective fraction=0.00889699
- Awbery1940: n=4, relative RMSE=0.0434947, objective fraction=0.0374017
- Bendick1982: n=40, relative RMSE=0.0550625, objective fraction=0.584431
- Braun1965: n=7, relative RMSE=0.00670866, objective fraction=0.00155714
- Cezairliyan1974: n=18, relative RMSE=0.0330633, objective fraction=0.0972571
- Dench1963: n=11, relative RMSE=0.0435219, objective fraction=0.102983
- Hultgren1973: n=7, relative RMSE=0.0263207, objective fraction=0.0239689
- Kollie1969: n=6, relative RMSE=0.0688054, objective fraction=0.140396
- Wallace1960: n=4, relative RMSE=0.0125397, objective fraction=0.0031088

## Temperature-range experimental residuals

- [None, 100.0) K (None = unbounded): n=1, relative RMSE=unavailable, objective fraction=0
- [100.0, 300.0) K (None = unbounded): n=3, relative RMSE=0.0344319, objective fraction=0.0175793
- [300.0, 1000.0) K (None = unbounded): n=15, relative RMSE=0.014402, objective fraction=0.0153777
- [1000.0, 2000.0) K (None = unbounded): n=85, relative RMSE=0.0479772, objective fraction=0.967043
- [2000.0, None) K (None = unbounded): n=0, relative RMSE=unavailable, objective fraction=unavailable

## Parameter review

Only explicit configured bounds are checked; defaults are not inferred.

- einstein.theta: 309; requested=fix, effective=fix; bounds=not_checked
- xiong.beta: 0.7; requested=fix, effective=fix; bounds=not_checked
- xiong.p: 0.25; requested=fix, effective=fix; bounds=not_checked
- xiong.Tn: 67; requested=fix, effective=fix; bounds=not_checked
- symbolic.a: 0.00544538; requested=fit, effective=fit; bounds=interior
- symbolic.b: 2e-13; requested=fit, effective=fit; bounds=near_lower
- melt.T_melt: 1811; requested=fix, effective=fix; bounds=not_checked
- melt.liquid_Cp: 46; requested=fix, effective=fix; bounds=not_checked
- melt.a: 21.0566; requested=fit, effective=fix; bounds=not_checked
- melt.b: 5e+18; requested=fit, effective=fit; bounds=at_lower
- melt.c: -8.44438e+39; requested=fit, effective=fit; bounds=interior
- melt.solid_enthalpy: -16500.7; requested=fix, effective=fix; bounds=not_checked
- melt.solid_entropy: -113.528; requested=fix, effective=fix; bounds=not_checked
- offset.HM: 182.932; requested=fix, effective=fix; bounds=not_checked
- offset.SM: -187.138; requested=fix, effective=fix; bounds=not_checked
- two-state.a: 10115.5; requested=fit, effective=fit; bounds=interior
- two-state.b: -3.19205; requested=fit, effective=fit; bounds=interior

## Review notes

- Candidate outcome is not_converged; see optimizer diagnostics.
- Synthetic targets are not measurements and are summarized separately.
- Some fitted parameters are near, at, or outside explicit bounds.
- Some requested fitted parameters became fixed in the backend.
- In-sample descriptive diagnostics only; no acceptance or export approval.

## Plots

![Cp fit and low-temperature detail](plots/cp_fit.png)

![Absolute and relative residuals](plots/residuals.png)

![Parity](plots/parity.png)

Lines join objective-row predictions, not a dense validation grid.
No uncertainties, independent validation, or model-selection scores
are inferred. See candidate.json and provenance.json for evidence.
