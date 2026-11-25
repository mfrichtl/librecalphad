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
  "status": 0,
  "message": "Optimization terminated successfully.",
  "method": "Nelder-Mead",
  "iterations": 974,
  "evaluations": 1517,
  "model_evaluations": 1517
}
```

Reported objective: 3.78421
Recomputed objective from supplied rows: 3.78421

## Goodness of fit (unweighted, in-sample)

Errors are predicted minus observed. Relative statistics exclude zeros.
Missing/nonfinite residuals are excluded from metrics; inspect counts.

| Scope | Points | Usable errors | Bias | MAE | RMSE | Relative RMSE | Zero violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| experimental | 707 | 707 | -0.104918 | 1.70076 | 3.33576 | 0.142394 | 0 |
| synthetic | 11 | 11 | 0.444023 | 0.908129 | 1.02108 | 0.022232 | 0 |
| all_objective_rows | 718 | 718 | -0.0965082 | 1.68861 | 3.31252 | 0.141324 | 0 |

## Per-reference experimental residuals

See diagnostics.json for counts, metrics, and objective contributions.

- Anderson (1962): n=22, relative RMSE=0.0673738, objective fraction=0.00697619
- Awbery (1940): n=15, relative RMSE=0.104442, objective fraction=0.0114303
- Bendick (1982): n=33, relative RMSE=0.146838, objective fraction=0.0481994
- Braun (1965): n=36, relative RMSE=0.0757476, objective fraction=0.0144296
- Cezairliyan (1974): n=12, relative RMSE=0.0167517, objective fraction=0.00023524
- Duyckaerts (1939): n=36, relative RMSE=0.280012, objective fraction=0.197183
- Eucken (1930): n=27, relative RMSE=0.248566, objective fraction=0.116536
- Hultgren (1973): n=16, relative RMSE=0.0678404, objective fraction=0.00514412
- Keesom (1939): n=77, relative RMSE=0.287017, objective fraction=0.443117
- Kelley (1943): n=29, relative RMSE=0.0628649, objective fraction=0.00800624
- Kollie (1965): n=32, relative RMSE=0.0831031, objective fraction=0.0154382
- Kollie (1966): n=77, relative RMSE=0.0398808, objective fraction=0.00855522
- Kollie (1969): n=43, relative RMSE=0.0246835, objective fraction=0.00183018
- Orr (1967): n=28, relative RMSE=0.0554459, objective fraction=0.00601328
- Pallister (1949): n=22, relative RMSE=0.060112, objective fraction=0.00555339
- Rogez (1980): n=17, relative RMSE=0.109221, objective fraction=0.014167
- Schroeder (1969): n=68, relative RMSE=0.0695169, objective fraction=0.0229564
- Simon (1935): n=17, relative RMSE=0.167566, objective fraction=0.0333452
- Stepakoff (1968): n=52, relative RMSE=0.0675423, objective fraction=0.0165718
- Wallace (1960): n=25, relative RMSE=0.111687, objective fraction=0.021785
- Witusiewicz (2003): n=23, relative RMSE=0.0396548, objective fraction=0.00252659

## Temperature-range experimental residuals

- [None, 100.0) K (None = unbounded): n=163, relative RMSE=0.270998, objective fraction=0.831115
- [100.0, 300.0) K (None = unbounded): n=111, relative RMSE=0.0632767, objective fraction=0.0310473
- [300.0, 1000.0) K (None = unbounded): n=219, relative RMSE=0.0349672, objective fraction=0.0187059
- [1000.0, 2000.0) K (None = unbounded): n=214, relative RMSE=0.0892688, objective fraction=0.119132
- [2000.0, None) K (None = unbounded): n=0, relative RMSE=unavailable, objective fraction=unavailable

## Parameter review

Only explicit configured bounds are checked; defaults are not inferred.

- einstein.theta: 293.536; requested=fit, effective=fit; bounds=not_checked
- melt.T_melt: 1811; requested=fix, effective=fix; bounds=not_checked
- melt.liquid_Cp: 46; requested=fix, effective=fix; bounds=not_checked
- melt.a: 21.0566; requested=fit, effective=fix; bounds=not_checked
- melt.b: 2.81587e+20; requested=fit, effective=fit; bounds=not_checked
- melt.c: -1.41522e+40; requested=fit, effective=fit; bounds=not_checked
- melt.solid_enthalpy: -18232.5; requested=None, effective=None; bounds=not_checked
- melt.solid_entropy: -124.818; requested=None, effective=None; bounds=not_checked
- offset.HM: 725.525; requested=fix, effective=fix; bounds=not_checked
- offset.SM: -164.533; requested=fix, effective=fix; bounds=not_checked
- symbolic_LT.a: 0.00628594; requested=fit, effective=fit; bounds=interior
- symbolic_LT.b: 6.50304e-13; requested=fit, effective=fit; bounds=interior
- xiong.beta: 2.59634; requested=fit, effective=fit; bounds=not_checked
- xiong.p: 0.37; requested=fix, effective=fix; bounds=not_checked
- xiong.Tc: 1042.29; requested=fit, effective=fit; bounds=not_checked

## Review notes

- Synthetic targets are not measurements and are summarized separately.
- Some requested fitted parameters became fixed in the backend.
- In-sample descriptive diagnostics only; no acceptance or export approval.

## Plots

![Cp fit and low-temperature detail](plots/cp_fit.png)

![Absolute and relative residuals](plots/residuals.png)

![Parity](plots/parity.png)

Lines join objective-row predictions, not a dense validation grid.
No uncertainties, independent validation, or model-selection scores
are inferred. See candidate.json and provenance.json for evidence.
