# KITE engine map

[Quick start](../README.md) · [Scientific reference](reference.md) · [Search evidence](search-evidence.md)

The [engine package](../composite_krr/) owns a single configured fit. Study
matrices, scheduler settings, source bundles and collection belong in
[experiments](../../experiments/README.md). The KITE optimizer and Staged
Bayes share estimators, fold caches and reporting. The Python package name
`composite_krr` keeps existing imports and serialized identities stable.

## Follow one run

1. [kite.py](../kite.py) selects the current template and shares its parser
   with [krr_cli.py](../krr_cli.py). [main.py](../main.py) runs frozen configs.
   Use
   `from composite_krr.config import KRRConfig, run` for a Python caller.
   [Resolution](../composite_krr/config/resolution.py) owns paths and overrides.
2. The [runner](../composite_krr/runner.py) captures the
   [source identity](../composite_krr/provenance.py), loads descriptors and targets,
   [prepares splits](../composite_krr/data/splits.py), warms up the backend
   and builds the [estimator](../composite_krr/estimators/factory.py).
   For a fixed-parameter fit, import `CompositeKRREstimator` or
   `CompositeNystromKRREstimator` from `composite_krr.estimators`.
3. [Search options](../composite_krr/search/options.py) pass the training
   pool and inner splits to [search orchestration](../composite_krr/search/orchestration.py).
   Each fold fits its preprocessing on its own training rows. The winning
   parameters go to [refit](../composite_krr/search/refit.py).
4. [Evaluation](../composite_krr/reporting/evaluation.py) keeps alignment
   on the training pool and scores held-out rows separately.
   The [artifact writer](../composite_krr/reporting/artifacts.py) records run outputs.

## Find a change

| Question | Implementation |
|---|---|
| Which settings are legal? | [Schema](../composite_krr/config/schema.py), [validation](../composite_krr/config/validation.py) and [legacy translation](../composite_krr/config/legacy.py) |
| How do rows become feature blocks and targets? | [Block shapes](../composite_krr/data/blocks.py), [preprocessing](../composite_krr/data/preprocessing.py), [target readout](../composite_krr/data/readout.py) |
| Which distances and kernel terms are used? | [Kernel functions](../composite_krr/kernels/functions.py), [bandwidth](../composite_krr/kernels/bandwidth.py), [metrics](../composite_krr/kernels/metrics.py), [mixing](../composite_krr/kernels/mixing.py) |
| How do I change device selection or Torch batching? | [Runtime](../composite_krr/backends/torch_runtime.py), [pairwise distances](../composite_krr/backends/torch_distances.py), [batched scoring](../composite_krr/backends/torch_scoring.py) |
| How are model inputs interpreted and restored? | [Estimator inputs](../composite_krr/estimators/inputs.py), [saved models](../composite_krr/estimators/saved_model.py) |
| Where is the solve performed? | [Exact](../composite_krr/estimators/exact.py) dispatches to [NumPy](../composite_krr/backends/numpy_solver.py) or [Torch](../composite_krr/backends/torch_solver.py). [Nyström](../composite_krr/estimators/nystrom.py) owns its approximation. |
| What can be reused across CV candidates? | [Exact cache](../composite_krr/cv/cache.py), [fold construction](../composite_krr/cv/folds.py), [Nyström cache](../composite_krr/cv/nystrom_cache.py), [scoring](../composite_krr/cv/scoring.py), [memory policy](../composite_krr/cv/memory.py) |
| How are candidates proposed and compared? | [Stage schedule](../composite_krr/search/stages.py), [random search](../composite_krr/search/random.py), [Bayesian search](../composite_krr/search/bayesian.py), [trial journal](../composite_krr/search/evidence.py) |
| How does KITE expand and refine a mixture? | [Loss](../composite_krr/search/kite/objective.py), [gradients](../composite_krr/search/kite/gradients.py), [screening](../composite_krr/search/kite/screening.py), [G4 optimization](../composite_krr/search/kite/optimization.py), [local refinement](../composite_krr/search/kite/refinement.py) |

## Imports and tests

Run Staged Bayes and KITE through [main.py](../main.py) with a versioned
configuration. All commands at the repository root use the same package
as Python callers. The [descriptor reader](../composite_krr/data/storage.py)
also loads directly from a file for bank verification. Its exact bytes are
pinned in study configurations.

Mirror the package path in [tests/](../tests/) and point mocks at the module
that uses the symbol. From the checkout, run a focused test module with
`.venv/bin/python -m unittest tests.search.kite.test_g4` or discover the
full suite with `.venv/bin/python -m unittest discover -v`. The
[package tests](../tests/test_package.py) check isolated imports and solver
startup. For the Newton CUDA check, use `python -m tests.cv.test_cv_equivalence`
on the allocated GPU. Unittest discovery exercises the CPU version.

For old imports, Python settings files or pickles that name root modules,
use the run's recorded source revision. The last checkout before the root
cleanup was `a8d6874`.
