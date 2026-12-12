# Composite Kernel Ridge Regression

Fit exact or Nyström kernel ridge regression to one or more atomistic targets.
Each descriptor block has its own kernel. A configuration can also combine
blocks through kernel products.

**Composite-KRR** is the fitting engine. **KITE** (Kernel Improvement through
Tuning and Expansion) is its [gradient-based optimizer family](docs/reference.md#optimizer-names-for-comparisons).
Both KITE and Staged Bayes use the same configuration CLI and fitting entry point.

[Full reference](docs/reference.md) · [Search evidence](docs/search-evidence.md) · [Study examples](../experiments/README.md#study-examples)

## JSON configuration and CLI

Run these commands inside `Composite-KRR/`. For a fresh checkout, use
`uv sync --locked`. To check the [KITE 1.1 preset](presets/kite-1.1.json)
without loading any arrays or starting a fit, run

```bash
.venv/bin/python krr_cli.py validate presets/kite-1.1.json --no-check-paths
```

For a new fit, generate a copy with
`.venv/bin/python krr_cli.py template --preset kite-1.1 --output run.json`.
Edit the descriptor IDs and paths, target, split, execution settings and
output directory. Paths resolve from the config file, including overrides.
The preset requests PyTorch on a GPU. Choose a backend available on your
machine and check the worker counts before running a fit.

Once inputs are available, validate the files and run the configured fit.

```bash
.venv/bin/python krr_cli.py validate run.json
.venv/bin/python main.py --config run.json
```

The [configuration reference](docs/reference.md#json-configuration-and-cli)
covers templates, schema, migration and portable paths. For random splits
choose either `split.n_train` (training plus CV) or `split.train_fraction`.
For predefined splits supply the training, inner validation and test indices.
Use [experiments](../experiments/README.md) for study matrices, cluster
resources and finalization.

## Where to edit the code

| Change | Start here | Focused test |
|---|---|---|
| Schema, CLI or run orchestration | [schema](config_schema.py), [CLI](krr_cli.py), [runner](runner.py) | [configuration](tests/test_run_config.py) |
| Exact and Nyström estimators | [estimators](composite_krr/estimators/), [NumPy](class_CompositeKRR.py), [Torch](torch_exact_krr.py) | [CV equivalence](test_cv_equivalence.py) |
| Kernel combinations | [product and weight logic](kernel_mixing.py) | [products](test_kernel_products.py) |
| Search and fold scoring | [stages](search_random.py), [Bayes](search_bayes.py), [scoring](cached_scoring.py) | [recentered search](tests/test_recentered_search.py) |
| G4 optimizers and H20 distances | [optimizer](g4.py), [metrics](metric_search.py) | [G4](tests/test_g4.py), [distances](tests/test_metric_search.py) |
| Alignment and diagnostics | [alignment](kernel_alignment.py) | [alignment](tests/test_kernel_alignment.py) |
| CV memory | [memory controls](composite_krr/cv_memory.py) | [memory](tests/test_cv_memory.py) |
| Predictions from saved models | [model restoration](saved_model.py) | [saved models](tests/test_saved_model.py) |

The [full code map](docs/reference.md#where-to-edit-the-code) covers device
selection, descriptor storage, preprocessing and compatibility imports.

## Tests

```bash
.venv/bin/python -m unittest tests.test_run_config tests.test_kernel_alignment
```

Run `.venv/bin/python -m unittest discover -v` from this directory for the full
suite. Put new tests in [tests/](tests/) and use the `tests.` prefix for individual
modules. Six tests stay at the root because cluster profiles or experiment tools
call them directly. Device-specific coverage depends on the installed backend.

## Search controls and evidence

The plain template uses [Staged Bayes](docs/reference.md#search-controls-and-evidence).
The [KITE 1.1 preset](docs/reference.md#kite-11-release) starts with exact,
additive KRR and device-cached float64 PyTorch distances. Record the resolved
configuration, search budget and source revision. For reproductions, retain
the original protocol and seeds.

- [G4 and H20](docs/reference.md#g4-convergence-searches) covers convergence,
  screening, distance strategies and evaluation limits.
- [Reading run logs](docs/reference.md#reading-run-logs) explains verbosity and
  timing. The [journal guide](docs/search-evidence.md) describes saved evidence.
- [Multi-target learning](docs/reference.md#multi-target-learning) covers
  shared splits, target transforms and per-task metrics.

## Kernel alignment analysis

For new studies enable both `reporting.kernel_alignment.enabled` and
`reporting.kernel_alignment.include_target` unless requested otherwise.
Retain [alignment artifacts and sampled indices](docs/reference.md#kernel-alignment-analysis)
from the training/CV pool. Select model variants using CV and reserve the test
set for final evaluation.
