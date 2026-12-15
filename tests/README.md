# Tests

Tests are organized **by library domain**. Each `tests/<domain>/` folder can
contain two kinds of files:

- **`test_*.py`** — fast, self-contained `pytest` tests on synthetic data.
  The files listed below run **on every push** in CI (see
  `.github/workflows/tests.yml` and `testpaths` in `pyproject.toml`); they stay
  atomic (seconds each, no external data, no torch).
- **other `.py` / `.qmd` files** — example/demo scripts for that domain. They
  typically produce plots (pdf/png, git-ignored) and some need `torch`
  (`pip install -e ".[torch]"`) or real analysis data. Run them manually,
  e.g. `python tests/gm2/Zeta_function.py`.

## How to run

```bash
# unit tests only (what CI runs; selected by testpaths in pyproject.toml)
pytest

# with coverage report
pytest --cov=lattice_data_tools --cov-report=term-missing

# a single file or folder
pytest tests/statistics/test_bootstrap.py

# a single domain demo
python tests/resampling/correlated_bootstraps.py
```

The package must be importable: either install it once (`pip install -e .`)
or rely on the root `conftest.py` fallback when running through `pytest`.

## Unit tests (run in CI)

| file | what it tests |
|---|---|
| `statistics/test_bootstrap.py` | bootstrap resampling: shapes, means, bias, binning, parametric Gaussian samples |
| `statistics/test_covariance_matrix_bts.py` | covariance-matrix estimation from bootstrap samples |
| `statistics/test_jackknife.py` | jackknife resampling: shapes, mean, error, blocked `np.mean` |
| `statistics/test_model_averaging.py` | information criteria (AIC), weights, CDF-based averaging |
| `lattice_correlators/test_effective_curves.py` | effective masses / amplitudes and effective-mass fits |
| `lattice_correlators/test_gevp.py` | Generalized Eigenvalue Problem on synthetic SPD correlator matrices |
| `fit/test_fitting.py` | non-linear least squares (`fit_xyey`, `fit_xiyey`), polynomial fits |
| `FVE/test_luescher_condition.py` | Luescher quantization condition with the Gounaris-Sakurai phase shift |
| `dictionaries/test_nesteddict.py` | `NestedDict` behaviours (auto-vivification, pickling, ...) |
| `workflows/test_workflow.py` | experimental `AnalysisWorkflow` |
| `chpt/test_chpt.py`, `chpt/test_g1.py` | chiral perturbation theory $g_1$, $g_2$ finite-volume sums |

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
