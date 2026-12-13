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

Start with the [engine map](docs/architecture.md) for module ownership and the
order of a fit. Import engine code from [composite_krr/](composite_krr/).

| Change | Start here | Focused test |
|---|---|---|
| Configuration and runs | [schema](composite_krr/config/schema.py), [runner](composite_krr/runner.py) | [configuration](tests/config/test_run_config.py) |
| Fitting and prediction | [estimators](composite_krr/estimators/), [backends](composite_krr/backends/) | [saved models](tests/estimators/test_saved_model.py) |
| Kernel combinations | [products and weights](composite_krr/kernels/mixing.py) | [products](tests/kernels/test_kernel_products.py) |
| Search and fold scoring | [stages](composite_krr/search/stages.py), [scoring](composite_krr/cv/scoring.py) | [recentered search](tests/search/test_recentered_search.py) |
| KITE and H20 | [optimization](composite_krr/search/kite/optimization.py), [metrics](composite_krr/kernels/metrics.py) | [G4](tests/search/kite/test_g4.py) |
| Alignment and diagnostics | [alignment](composite_krr/reporting/alignment.py) | [alignment](tests/reporting/test_kernel_alignment.py) |

## Tests

```bash
.venv/bin/python -m unittest tests.config.test_run_config tests.reporting.test_kernel_alignment
```

From the workspace root, `experiments/check standard Composite-KRR` runs
[Ruff, ty and the CPU suite](../experiments/README.md#tests).
Use `experiments/check types Composite-KRR` for type checks alone.
Tests mirror the package under [tests/](tests/). Device-specific coverage
depends on the installed backend.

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

## Fit outputs

A native fit writes full numerical evidence, predictions, split indices, metrics
and a log. New structured plans use [compact finalization](../reports/README.md#run-records)
after scientific verification. Set `reporting.render_plots` to true for immediate
PNGs or generate selected figures later. Set `reporting.save_model` to true
only when you need the [fitted estimator](docs/reference.md#inference-export)
for inference. Both flags default to false.

## Kernel alignment analysis

For new studies enable both `reporting.kernel_alignment.enabled` and
`reporting.kernel_alignment.include_target` unless requested otherwise.
Retain [alignment artifacts and sampled indices](docs/reference.md#kernel-alignment-analysis)
from the training/CV pool. Select model variants using CV and reserve the test
set for final evaluation.
