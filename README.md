# Weather and vascular events — portable statistical analysis code

This package contains eight portable Python modules implementing model-design,
estimation and inference procedures used in the weather and vascular events
study. It includes deterministic, invented in-memory examples; it does not
contain study data or historical archived fits.

## Contents

- `Portable_Primary_Models.py`: P40/P41 design, temperature cross-basis and
  Poisson GLM inference with Driscoll–Kraay covariance.
- `Portable_Extended_Models.py`: temperature variants, date restrictions,
  disease-specific and other sensitivity analyses.
- `Portable_Advanced_Models.py`: distributed-lag and net-change models,
  contrasts, joint Wald tests and frozen-design meteorological exclusions.
- `Portable_Heterogeneity_and_Allocation.py`: joint disease-specific inference
  and hypothetical allocations under explicitly defined suppression scenarios.
- `Portable_Historical_Models.py`: numerical Poisson, OLS and NB2 fitting core.
- `Portable_NB2_and_Cluster_Inference.py`: strict NB2 optimisation and historical
  one- and two-way cluster sandwich inference.
- `Portable_Historical_Development_and_Lag.py`: exposure information, DK,
  lag contrasts and IRLS covariance diagnostics.
- `Portable_Historical_Diagnostics.py`: residuals, calendar-lag ACF and numerical
  optimum/design equivalence diagnostics.

See METHODS_COVERAGE.md for supported procedures and exclusions.

Inputs for the analysis functions are caller-supplied authorised in-memory
analytical frames or numerical designs, with the input contract documented in
each module. Correct sample definitions, reference domains, outcome
reconstruction and preprocessing are required; these modules alone do not
construct the historical study panel from source files. The hypothetical
allocation scenarios neither estimate the true withheld counts nor constitute
formal multiple imputation.

## Tested environment and synthetic examples

The earlier author-local clean-environment audits used Windows AMD64, Python
3.12.9 and eleven pinned binary dependencies. The supplied version lock and
wheel hashes correspond to that platform. Wheel availability or reproducibility
on other operating systems has not been established. The wheel files themselves
are not included. In a separate environment, install exactly the pinned
dependencies using the hashed requirements (requires availability of the matching
wheels from the package index). For example, on Windows PowerShell, with Python
3.12.9 already installed, run from this directory:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip --isolated install --only-binary=:all: --no-deps --require-hashes -r requirements-hashed.txt
.\.venv\Scripts\python.exe -m pip check
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:BLIS_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B Portable_Primary_Models.py --synthetic
.\.venv\Scripts\python.exe -B Portable_Extended_Models.py --synthetic
.\.venv\Scripts\python.exe -B Portable_Advanced_Models.py --synthetic
.\.venv\Scripts\python.exe -B Portable_Heterogeneity_and_Allocation.py --synthetic
.\.venv\Scripts\python.exe -B Portable_Historical_Models.py
.\.venv\Scripts\python.exe -B Portable_NB2_and_Cluster_Inference.py
.\.venv\Scripts\python.exe -B Portable_Historical_Development_and_Lag.py
.\.venv\Scripts\python.exe -B Portable_Historical_Diagnostics.py
```

These examples exercise the methods using synthetic inputs only. They are
not intended to reproduce the published effect estimates. The separate
author-local audit independently reran the study analyses using restricted
inputs. Historical NB-P3 exact coefficient reproduction remains an explicit
exception, notwithstanding successful reproduction of historical S4B
inference and verification of a strict independent optimum. Numerical agreement
within the original tolerances is not a claim of exact bitwise equality.

## Study data and scope

See DATA_AVAILABILITY.md. This code package is not the full restricted
research repository: local preprocessing, data/archives and verification
adapters are not included. No access to restricted inputs is granted by this
package.

The code and associated package documentation are licensed under MIT; see LICENSE.
The licence does not apply to NFZ data, meteorological source data, restricted
artifacts, third-party materials or the study's publication tables and figures.
Publication results remain in the article and its supplements.
