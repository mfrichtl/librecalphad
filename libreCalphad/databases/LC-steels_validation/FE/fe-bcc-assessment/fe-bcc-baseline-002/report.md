# Fe BCC baseline-only Cp export review

- Unapproved. No Cp refit, thermochemical observation selection, or H/S offset fit.
- Per mole of Fe atoms; vacancies excluded; J/mol Fe and J/(mol Fe K); no conversion.
- Reproduced 718 saved Cp rows exactly. Compared 1082 positive temperatures with the generated database.
- Largest sampled Cp export discrepancy: -2.27917209 J/(mol Fe K) at 1042.28732444 K.
- XML round-trip max |Cp change|: 2.279 J/(mol Fe K).
- XML stored Tc is 1042.28732444 K versus 1042.287324440002 K in the candidate. At the original exact Tc the rounded XML model is on the other side of the discontinuity.
- Excluding that exact-temperature sample, largest export discrepancy: -0.71148786 J/(mol Fe K) at 1811.00000000 K.
- Seed and plugin SER are recorded separately; no reconciliation was attempted.
- See baseline.json for preservation, shared-symbol consumers, and limitations.

| T (K) | Fitted Cp | Generated before XML | Generated after XML | After XML − fitted |
|---|---|---|---|---|
| 1042.28632444 | 64.60831583 | 64.60850876 | 64.60850876 | 0.00019293 |
| 1042.28732444 | 64.60854585 | 64.60873878 | 62.32937376 | -2.27917209 |
| 1042.28832444 | 62.32871356 | 62.32889881 | 62.32889881 | 0.00018525 |
| 1810.99900000 | 43.64502096 | 43.64510605 | 43.64510605 | 0.00008509 |
| 1811.00000000 | 43.64504130 | 42.93355343 | 42.93355343 | -0.71148786 |
| 1811.00100000 | 42.93351585 | 42.93360094 | 42.93360094 | 0.00008509 |

![CPM](plots/CPM.png)
![GM](plots/GM.png)
![HM](plots/HM.png)
![SM](plots/SM.png)
![DH](plots/DH.png)
![DS](plots/DS.png)
![Cp_export_error](plots/Cp_export_error.png)
