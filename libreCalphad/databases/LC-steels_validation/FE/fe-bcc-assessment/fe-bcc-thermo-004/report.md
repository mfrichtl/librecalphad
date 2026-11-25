# Fe BCC fixed-reference entropy fit

- Unapproved disposable Gibbs candidate for fe-bcc-003; no change to fitted Cp or live files.
- H(298.15 K)=0 by convention: ΔH=+697.038524696 J/mol Fe; XML H(298.15 K)=-1.82e-12.
- Equal-weight fit on 16 SM observations: ΔS=+173.648564978 J/(mol Fe K).
- Maximum Cp change after XML relative to the baseline on the same grid: 0.
- No Cp refit, experimental enthalpy anchor, SER reconciliation, or live changes.
- Hultgren GM is compared provisionally as G(T)−H(298.15 K); not fitted.
- DH/DS are diagnostic only; interphase/alloy effects, including GAS, were not evaluated.
- The known XML rounding branch flip at exact Tc and melt-boundary Cp mismatch are unchanged.
- This explicit-reference review is not a standard joint-offset trial for automatic implementation.

| Output | n | RMSE before | RMSE after | Unit |
|---|---:|---:|---:|---|
| SM | 16 | 173.649 | 0.358546 | J/(mol Fe K) |
| GM | 16 | 193145 | 234.318 | J/mol Fe |
| DH | 100 | 481.05 | 481.05 | J/mol Fe |
| DS | 57 | 0.654765 | 0.654765 | J/(mol Fe K) |

![SM fit](SM.png)
