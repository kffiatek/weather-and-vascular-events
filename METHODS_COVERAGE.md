# Methods and reproducibility scope

The eight modular Python files are independent in-memory implementations.
The additional three historical method modules expose selected procedures
from the author's numerical verification code, not the original private
adapters. Their standalone demonstrations generate invented inputs.

| Area | Module(s) |
| --- | --- |
| Primary P40/P41 design, temperature cross-basis and DK | Portable_Primary_Models |
| Sensitivity model variants, disease-specific fits and BH | Portable_Extended_Models |
| Lag contrasts, joint Wald tests and frozen exclusions | Portable_Advanced_Models |
| Joint disease covariance and hypothetical clinical allocations | Portable_Heterogeneity_and_Allocation |
| Poisson, OLS and NB2 fitting core | Portable_Historical_Models |
| NB2 likelihood/score/Hessian, strict optimum, CR1 station and two-way covariance | Portable_NB2_and_Cluster_Inference |
| Exposure residualisation, population SD, conditional Fisher information, DK bandwidth, lag/net contrasts and IRLS covariance | Portable_Historical_Development_and_Lag |
| Residuals, true calendar-day Pearson ACF, sample SD across stations, stationarity and invertible design checks | Portable_Historical_Diagnostics |

The final three modules accept numerical arrays supplied by a caller.
They do not automatically reconstruct every historical formula, sample,
contrast selection or publication table. S4C uses calendar-day Pearson
residual pairs, not observation-index pairs, with sample SD (ddof=1);
the exposure variability diagnostics use population SD (ddof=0).
Default historical IRLS covariance is distinguished from the information
matrix at final fitted weights. Historical NB-P3 approximate coefficients
are not embedded; the exact historical coefficient reproduction exception
remains even though the historical inference was numerically validated
and the independently optimised NB2 solution was stationary.

Not distributed: raw-to-panel database processing, historical station
eligibility and weather aggregation, private file readers, the original
clinical reconstruction and its unknown historical random seed, historical
study-specific orchestration/verification adapters, study inputs, numerical
archives, publication results and private evidence. The deterministic
hypothetical allocation code is for sensitivity analysis; it is not formal
multiple imputation and does not recover true suppressed counts. No public
real-data reproduction claim is made. The author-local clean-environment
reproduction with restricted inputs is documented separately in the study.

Code and associated package documentation are under the MIT licence;
this licence does not extend to restricted data or third-party materials.
