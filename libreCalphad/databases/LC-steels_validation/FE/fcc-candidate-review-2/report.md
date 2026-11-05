# Unapproved candidate-fit report

Candidate outcome: **converged**.
Numerically valid: **True**.
Bundle completion is not convergence, acceptance, or export approval.

Normalization declaration: Cp on the supplied FE-VA experimental measurement basis; no unit or site-ratio conversion applied; normalization not independently verified

## Optimizer

```json
{
  "performed": true,
  "success": true,
  "status": 2,
  "message": "`ftol` termination condition is satisfied.",
  "method": "trf",
  "iterations": null,
  "evaluations": 10,
  "model_evaluations": 80
}
```

Reported objective: 0.437224
Recomputed objective from supplied rows: 0.437224

## Goodness of fit (unweighted, in-sample)

Errors are predicted minus observed. Relative statistics exclude zeros.
Missing/nonfinite residuals are excluded from metrics; inspect counts.

| Scope | Points | Usable errors | Bias | MAE | RMSE | Relative RMSE | Zero violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| experimental | 98 | 98 | -0.112139 | 1.1268 | 1.41614 | 0.0415334 | 0 |
| synthetic | 11 | 11 | 0.0299518 | 1.60178 | 1.98361 | 0.0465516 | 0 |
| all_objective_rows | 109 | 109 | -0.0977999 | 1.17473 | 1.48329 | 0.0420719 | 0 |

## Per-reference experimental residuals

See diagnostics.json for counts, metrics, and objective contributions.

- Anderson1962: n=7, relative RMSE=0.0199169, objective fraction=0.0165948
- Awbery1940: n=4, relative RMSE=0.0380464, objective fraction=0.0346035
- Bendick1982: n=40, relative RMSE=0.0514493, objective fraction=0.616958
- Braun1965: n=7, relative RMSE=0.00767918, objective fraction=0.00246695
- Cezairliyan1974: n=18, relative RMSE=0.0358959, objective fraction=0.13861
- Dench1963: n=11, relative RMSE=0.0474068, objective fraction=0.147743
- Hultgren1973: n=7, relative RMSE=0.0297051, objective fraction=0.036914
- Wallace1960: n=4, relative RMSE=0.0159867, objective fraction=0.00610953

## Temperature-range experimental residuals

- [None, 100.0) K (None = unbounded): n=1, relative RMSE=unavailable, objective fraction=0
- [100.0, 300.0) K (None = unbounded): n=3, relative RMSE=0.0144723, objective fraction=0.00375514
- [300.0, 1000.0) K (None = unbounded): n=15, relative RMSE=0.0118021, objective fraction=0.0124866
- [1000.0, 2000.0) K (None = unbounded): n=79, relative RMSE=0.0456472, objective fraction=0.983758
- [2000.0, None) K (None = unbounded): n=0, relative RMSE=unavailable, objective fraction=unavailable

## Parameter review

Only explicit configured bounds are checked; defaults are not inferred.

- einstein.theta: 347.024; requested=fit, effective=fit; bounds=not_checked
- xiong.beta: 0.7; requested=fix, effective=fix; bounds=not_checked
- xiong.p: 0.25; requested=fix, effective=fix; bounds=not_checked
- xiong.Tn: 67; requested=fix, effective=fix; bounds=not_checked
- symbolic.a: 0.00547518; requested=fit, effective=fit; bounds=interior
- symbolic.b: 2e-13; requested=fit, effective=fit; bounds=near_lower
- melt.T_melt: 1811; requested=fix, effective=fix; bounds=not_checked
- melt.liquid_Cp: 46; requested=fix, effective=fix; bounds=not_checked
- melt.a: 21.0566; requested=fit, effective=fix; bounds=not_checked
- melt.b: 3.11203e+20; requested=fit, effective=fit; bounds=interior
- melt.c: -2.05648e+40; requested=fit, effective=fit; bounds=interior
- melt.solid_enthalpy: -16500.7; requested=fix, effective=fix; bounds=not_checked
- melt.solid_entropy: -113.528; requested=fix, effective=fix; bounds=not_checked
- offset.HM: 182.932; requested=fix, effective=fix; bounds=not_checked
- offset.SM: -187.138; requested=fix, effective=fix; bounds=not_checked
- two-state.a: 9407.36; requested=fit, effective=fit; bounds=interior
- two-state.b: -3.97892; requested=fit, effective=fit; bounds=interior

## Review notes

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
