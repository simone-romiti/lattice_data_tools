# Tests

Tests are organized **by library domain**, in two kinds of folders:

- **`unit/`** — fast, self-contained `pytest` tests on synthetic data.
  These run **on every push** in CI (see `.github/workflows/tests.yml`)
  and should stay atomic (seconds each, no external data, no torch).
- **`tests/<domain>/`** — example/demo scripts for each domain of the library.
  They typically produce plots (pdf/png, git-ignored) and some need `torch`
  (`pip install -e ".[torch]"`) or real analysis data. Run them manually,
  e.g. `python tests/gm2/Zeta_function.py`.

## How to run

```bash
# unit tests only (what CI runs)
pytest tests/unit

# with coverage report
pytest tests/unit --cov=lattice_data_tools --cov-report=term-missing

# a single domain demo
python tests/resampling/correlated_bootstraps.py
```

The package must be importable: either install it once (`pip install -e .`)
or rely on the root `conftest.py` fallback when running through `pytest`.

## Unit tests (`unit/`)

| file | what it tests |
|---|---|
| `test_bootstrap.py` | bootstrap resampling: shapes, means, bias, binning, parametric Gaussian samples |
| `test_covariance_matrix_bts.py` | covariance-matrix estimation from bootstrap samples |
| `test_effective_curves.py` | effective masses / amplitudes and effective-mass fits |
| `test_fitting.py` | non-linear least squares (`fit_xyey`, `fit_xiyey`), polynomial fits |
| `test_gevp.py` | Generalized Eigenvalue Problem on synthetic SPD correlator matrices |
| `test_jackknife.py` | jackknife resampling: shapes, mean, error, blocked `np.mean` |
| `test_luescher_condition.py` | Luescher quantization condition with the Gounaris-Sakurai phase shift |
| `test_model_averaging.py` | information criteria (AIC), weights, CDF-based averaging |
| `test_nesteddict.py` | `NestedDict` behaviours (auto-vivification, pickling, ...) |
| `test_workflow.py` | experimental `AnalysisWorkflow` |

## Demos by domain

| folder | contents |
|---|---|
| `fit/` | fits with errors on y only / on both x and y, polynomial fits |
| `model_averaging/` | Akaike Information Criterion: continuous, bootstrap, applied to sets of fits |
| `nested_sampling/` | Nested Sampling on synthetic data |
| `resampling/` | bootstrap/jackknife quarto notebooks, correlated (parametric) bootstraps, covariance matrix, MC histories, control variates, joblib parallelization |
| `gm2/` | g-2 window functions, Luescher Zeta function, PP finite-volume model (Gounaris-Sakurai) |
| `physical_point/` | physical-point quark-mass extrapolation |
| `lattice_artifacts/` | the lambda method for lattice-artifact reduction |
| `links/` | gauge configurations, canonical momenta (and their squares), trained momenta, Langevin dynamics, Haar-measure sampling (needs torch) |
| `machine_learning/` | L-CNN and L-CNN+MLP tests, L-CNN comparison, mode-selection study (needs torch) |
| `autodifferentiation/` | automatic differentiation checks (needs torch) |
| `pinn/` | strong-coupling eigenstates with Langevin/PINN sampling (needs torch) |
| `symmetries/` | imposing T/2 symmetry on correlators |
| `dictionaries/` | nested-dictionary utilities demo |
| `old/` | superseded scripts and outputs, kept for reference |

## Conventions

- Every script inserts the repository parent into `sys.path` via
  `Path(__file__)`, so it runs from any working directory (installing the
  package makes this step redundant).
- Notebooks that double as documentation (`*.qmd`) are rendered with
  `quarto render <file>.qmd`.
- Generated outputs (pdf/png/html) are **not** committed.
