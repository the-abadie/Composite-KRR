# KITE reference

[Quick start](../README.md) · [JSON and CLI](#json-configuration-and-cli) · [KITE](#kite-11-release) · [Kernel alignment](#kernel-alignment-analysis) · [Search](#search-controls-and-evidence) · [G4 and H20](#g4-convergence-searches) · [Multiple targets](#multi-target-learning) · [Sweeps](#sweeps-and-hpc-jobs)

Run the examples from `KITE/` unless stated otherwise.

Fit exact or Nyström kernel ridge regression to one or more targets using
descriptor-specific kernels and optional kernel products. Start a configured run
with `kite.py run <path>`. The [configuration guide](#json-configuration-and-cli)
describes splits, preprocessing, search and output.

## Where to edit the code

The [engine map](architecture.md) traces a run from configuration through
evaluation. It links each task to its implementation. For a typical change,
start with the [focused tests](../README.md#tests).

When using the engine from a checkout, import `CompositeKRREstimator` or
`CompositeNystromKRREstimator` from `composite_krr.estimators`. To load a
model serialized with earlier import paths, use its recorded engine revision.

## Search controls and evidence

**[KITE 1.2 standard](../presets/kite-1.2.json)** reuses staged screening
distances across cycles with a 6 GiB host cap per search. It keeps
the [KITE 1.1](#kite-11-release) preprocessing, precision and search budget.
See [cache options](#reusing-staged-g4-distances) to resize or disable it.

When a structured config omits search settings, Staged Bayes uses random stages 200/200/50 and four 50-trial
recentered Bayesian rounds (650 evaluations total), with 0.6-decade local
alpha/gamma radius, weight-logit radius 3, multivariate TPE and eligible same-run
observation reuse. Each fit starts from scratch. Explicit configs override these
defaults; reproduce historical runs with their complete saved configs and sources.

The [G4 optimizers](#g4-convergence-searches) use explicit evaluation budgets.
The [H20 distance strategies](#optional-h20-distance-strategies) include M4a.
Recent ADED studies select H20, M4a and three inner folds in their study
configs. The engine still defaults to five folds for random splits.
For a predefined split, the validation file supplies the inner folds.

### Reading run logs

The top-level `verbosity` setting controls the console and `run.log`.

| Level | Output |
|---|---|
| `0` | Warnings, failures, key scores and total runtime |
| `1` (default) | Run identity, split size, cache and refit timing, and search progress |
| `2` | Debug details including per-fold preprocessing times, cache sizes and transfers, gamma bounds and the full runtime breakdown |

G4 progress includes elapsed search time, trial count, best CV MAE, cycle gains
and the stop reason. During long stages the next successful trial after a
minute of silence emits a progress update. Use level 2 when reproducing a
profiling study that parses `Preprocessing fold=...` records.

Use `search_history.jsonl` for individual trials and optimizer decisions,
`search_summary.json` for the search summary and `run_metrics.json` for
completed metrics and timings. These records are independent of log verbosity.

Configured runs save numerical trial parameters, fold scores, adaptive bounds and timing
with an independent optimizer-seed option. Search widths, TPE settings and
meaningful-progress patience are configurable. See [search controls and saved
evidence](../docs/search-evidence.md) for the complete config and artifact format.

## Extensive energy readouts

Exact KRR optionally fits an elemental reference and/or learns energy per atom
before the configured target normalization. The existing descriptor arrays, feature preprocessing and kernel geometry stay
unchanged. For example, use this structured target configuration.

```json
"target": {
  "path": "energies.npy",
  "normalization": "standard",
  "readout": {
    "descriptor": "block0",
    "size_column": 0,
    "elemental_baseline": "counts",
    "per_atom": true
  }
}
```

The reference block contains N in `size_column` and elemental coordinates in all
other columns. `elemental_baseline="counts"` uses absolute counts.
`"fractions"` reconstructs counts by multiplying the elemental fractions by N.
Both require nonnegative integral counts summing to positive integer N. The
baseline uses through-origin SVD least squares, excluding the redundant N
column and fitting no intercept. `"none"` disables the baseline. Set `per_atom`
independently. Enable at least one of the two options.

Each CV fold fits its own elemental reference on training labels, subtracts
that reference, optionally divides by N, and then fits the target preprocessor.
Predictions invert these operations before original-unit CV scoring and held-out
evaluation. The final refit uses only the outer-training/CV pool. There is no
test fitting, clipping, descriptor rescaling, extra kernel, or automatic change
to the search budget. Per-atom target scaling alone does not impose fragment
additivity on a model using the original global descriptors.

Native artifacts retain final coefficients/settings in `target_readout.json`
and actual cached CV-fold coefficients, target scalers and index hashes in
`target_readout_cv.json`. Both are checksummed in `run_metrics.json`. Target
alignment remains in original energy units. This option currently requires
exact KRR, original-unit search/alignment, no `model.linear_baseline` and no
kernel-contribution ablations. The legacy uppercase view and saved-coefficient
inference helper reject this option explicitly.

## Kernel alignment analysis

Enable post-fit centered kernel alignment (CKA) in a structured run config:

```json
"reporting": {
  "kernel_alignment": {
    "enabled": true,
    "max_samples": 1000,
    "include_products": true,
    "include_target": true,
    "target_space": "original"
  }
}
```

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Generate diagnostics after the final refit, before held-out evaluation. |
| `max_samples` | `1000` | Maximum training/CV rows, integer at least 3. Use all rows when the pool is smaller. |
| `include_products` | `true` | Compare base kernels followed by configured product terms in saved weight order. Set `false` for base kernels only. |
| `include_target` | `false` | Also report one alignment score per kernel term and target column. Requires `enabled=true`. |
| `target_space` | `"original"` | Use original targets or `"transformed"` targets from the final fitted target transformation. Independent of `search.target_space`; only used when `include_target=true`. |

The same fields work in structured TOML under `[reporting.kernel_alignment]`,
and appear in `krr_cli.py template` and `krr_cli.py schema`. For example:

```bash
.venv/bin/python krr_cli.py resolve run.json \
  --set reporting.kernel_alignment.enabled=true \
  --set reporting.kernel_alignment.include_target=true \
  --set reporting.kernel_alignment.max_samples=500 \
  --set 'output.directory="../outputs/alignment-seed12"' \
  --output configs/alignment-seed12.json
.venv/bin/python main.py --config configs/alignment-seed12.json
```

This option is independent of `reporting.kernel_contributions`; it performs no
additional model searches. Enabled or otherwise non-default alignment settings
require structured configuration. Conversion to the uppercase legacy view is
rejected instead of silently discarding them. The bundled `config.json` shows
the disabled options; old configs that omit them leave analysis disabled.
Existing alignment configs that omit `include_target` keep kernel–kernel reports
only. Setting `include_target=true` while `enabled=false` is a validation error.

For Gram matrices on the same rows, the statistic is:

```text
H = I - 11^T / n
CKA(K_i, K_j) = <H K_i H, H K_j H>_F / (||H K_i H||_F ||H K_j H||_F)
```

The analysis uses only the outer-training/CV pool, never held-out descriptors or
labels. A local RNG seeded with the recorded run seed samples uniformly without
replacement and retains the original training-pool order. The final model's
fitted normalization, spatial DCT, PCA, kernel types, and bandwidths are reused;
the sampled subset does not refit any transform. Each term is **unweighted**,
including terms whose fitted weight is zero. Products multiply unweighted base
Gram matrices elementwise, including repeated factors, before centering. An
affine linear baseline is not a separate kernel term.

Diagnostics run on CPU for NumPy, PyTorch, exact, and Nyström models. Base kernels
use the fitted descriptor precision; products and alignment calculations use
float64. Nyström reports compare exact base/product kernels on the sampled rows,
not their landmark approximation. With `s` sampled rows, `b` base kernels and `t`
reported terms, temporary kernel storage is `O((b+t)*s^2)` and pairwise alignment
work is `O(t^2*s^2)`, in addition to descriptor transforms and kernel construction.
Increasing `max_samples` can substantially increase memory and runtime, including
on GPU training jobs. Full Gram matrices are not saved.

The output directory receives:

| Artifact | Contents |
|---|---|
| `kernel_alignment.json` | Versioned report with the symmetric CKA matrix, term definitions, fitted weights and bandwidths, exact sampled global indices and local positions, precision, and diagnostic warnings. |
| `kernel_alignment.csv` | Labeled square alignment matrix in the same term order. |
| `kernel_alignment.png` | Heatmap, with undefined entries shown in gray. |
| `kernel_alignment_sample_indices.npy` | Exact global dataset row indices in matrix order. |
| `kernel_target_alignment.csv` | Optional term-by-target score matrix, with one labeled column per target. |
| `kernel_target_alignment.png` | Optional term-by-target heatmap, with undefined entries in gray. |

`run_metrics.json` includes an alignment summary and elapsed seconds, plus SHA-256
records for the artifacts actually written. Set `reporting.render_plots` to true
to include the PNGs in a configured fit. The standalone alignment function
keeps its `render_plots=True` default.
Its alignment summary also includes the target scores, names, and target space.
The JSON report uses schema version 2; the existing square `alignment` matrix and
pairwise CSV layout are preserved. Optional scores live in the JSON
`target_alignment` section; historical reports are not rewritten.
Timings are logged separately from final model
evaluation. Alignment artifacts are diagnostics, not authoritative model result
records; the workspace's `reports/` recording policy still applies to research runs.

Nondegenerate positive-semidefinite kernels have CKA in `[0, 1]`, with 1 indicating
proportional centered geometry on these rows. Symmetric indefinite kernels can
produce negative values; the diagnostic does not perform a PSD test. A constant
or zero kernel has undefined alignment: its row/column is JSON `null`, CSV blank,
and gray in the plot, with a warning and `constant` term status. Numerically zero
centered norms use a scale-relative `64 * float64 epsilon` tolerance. Fewer than
three available rows produce an all-undefined report with `insufficient_samples`
term statuses. Such reports have overall status `partial`.

Reports warn about nearly constant kernels (centered/raw Frobenius norm ratio
below `1e-8`) and nearly identity centered geometry (alignment with `H` above
`1 - 1e-6`). These are numerical diagnostic thresholds, not redundancy cutoffs.
Similarity depends on bandwidth, sample distribution, and sample count. This is
a post-fit description at selected hyperparameters, not an independent estimate
of predictive contribution. Use retrained individual/group CV ablations to
establish whether terms can be removed; keep kernel selection within training/CV
data and reserve held-out test data for final evaluation. No terms are pruned
automatically. See [Cortes et al. (2012)](https://www.jmlr.org/papers/v13/cortes12a.html)
and [Kornblith et al. (2019)](https://proceedings.mlr.press/v97/kornblith19a.html)
for centered alignment and its interpretation.

### Kernel–target alignment

With `reporting.kernel_alignment.include_target=true`, each reported unweighted
base/product term is compared with a separate linear target kernel for each
target column. For centered target vector `y_c` and centered term `K_c`:

```text
K_y = y_c y_c^T
KTA(K, y) = y_c^T K_c y_c / (||K_c||_F * ||y_c||_2^2)
```

Scores use exactly the kernel report's sampled global indices, in the same row
order. Only training/CV labels are passed to the diagnostic. No held-out labels
or predictions are read, and no transforms are refitted. `target_space="original"`
uses the full original target values; `"transformed"` reuses the final model's
target transformer, fitted on the complete outer-training/CV pool. This choice
is separate from the CV scoring space. For a model with an affine baseline,
both spaces still use full targets, not baseline residuals.

Multi-target reports contain one column per target in `target_names` order,
without pooling or weighting different physical units. Centered alignment is
invariant to an individual target's nonzero affine rescaling, so standardizing
a target alone does not change its score. Nonlinear transforms such as log can
change the score. A constant target on the sampled rows is undefined even when
the full training pool varies; its scores are JSON `null`, CSV blanks, and gray
cells, with `constant` target status and overall report status `partial`.
An undefined kernel or fewer than three available rows also gives undefined
target alignment. Target variation is evaluated in float64 after the selected
target transformation.

The calculation uses normalized centered target vectors without allocating
target Gram matrices. For `q` target columns it adds `O(q*s)` target-vector storage
and `O(t*q*s^2)` arithmetic to the kernel analysis. High target alignment indicates
target-relevant geometry on these samples; it does not measure unique contribution
beyond other kernels or replace CV prediction error. These are post-fit training
diagnostics. Any kernel or bandwidth selection based on them belongs within the
training/CV protocol, with an independent evaluation of the selection procedure.

The Python API compares the unweighted kernel terms of a fitted exact or
Nyström estimator (also accepted inside a fitted `TransformedTargetRegressor`):

```python
from composite_krr.reporting.alignment import analyze_kernel_alignment, centered_kernel_alignment

report = analyze_kernel_alignment(
    fitted_estimator, X_train_val, sample_indices=global_training_indices,
    max_samples=1000, include_products=True, random_state=12,
    output_dir="output/alignment",
)
score = centered_kernel_alignment(K_a, K_b)
```

For direct Python kernel–target analysis, pass matching training labels:

```python
report = analyze_kernel_alignment(
    fitted_estimator, X_train_val, y=y_train_val, include_target=True,
    target_space="original", target_names=["energy"],
    sample_indices=global_training_indices, random_state=12,
    output_dir="output/alignment",
)
```

The `target_alignment` report contains one score per kernel term and target
column, using the same sampled rows as the pairwise matrix. It compares each
term with the centered linear target kernel `np.outer(y, y)`, without allocating
that target Gram matrix. `target_space="transformed"` requires a fitted
`TransformedTargetRegressor` and reuses its final target transformation without
refitting. With an affine baseline, labels remain the full targets, not baseline
residuals. Constant sampled targets have undefined scores. When an output
directory is given, this also writes `kernel_target_alignment.csv` and
`kernel_target_alignment.png`; the JSON section is inside `kernel_alignment.json`.

`X_train_val` is the same raw sample-by-descriptor object matrix accepted by the
estimators. The analysis reuses fitted preprocessing and bandwidths without
refitting. Supply only training/CV rows, with matching global sample indices;
omitting indices uses local row positions. The returned JSON-compatible report
contains the alignment matrix, term definitions, fitted weights, sample indices,
and diagnostic warnings. It writes JSON, matrix CSV, PNG heatmap, and sampled
indices when `output_dir` is provided. `centered_kernel_alignment` accepts two
same-order square Gram matrices and returns `None` for zero centered norm.

High alignment identifies similar geometry; use retrained CV ablations to
establish whether a term can be removed for a particular prediction task.

## Additive and multiplicative kernels

Each descriptor has its own kernel and bandwidth. Set its `kernel` field to
one of the following for NumPy or PyTorch, exact or Nyström, including cached
scoring. For example, `{"id":"angular","path":"angular.npy","kernel":"matern52"}`.
Let `z = gamma * ||x-y||²₂` after preprocessing, with `gamma = 1/(2ℓ²)`.

| Kernel ID | Similarity |
|---|---|
| `rbf` | exp(−z) |
| `laplacian` | exp(−gamma · ‖x−y‖₁) |
| `matern32` | (1+t) exp(−t), t = √(6z) |
| `matern52` | (1+t+t²/3) exp(−t), t = √(10z) |
| `rational_quadratic` | 1/(1+z), fixed shape α = 1, independent of the KRR ridge penalty |

For these fixed kernels, Matérn and rational quadratic reuse RBF squared Euclidean distances. PyTorch evaluates
the kernels on the compute device, including CUDA and batched packed CV.
Matérn uses a temporary polynomial buffer of at most 64 MiB for contiguous
float64 batches during inference and CV. Alignment reporting runs on CPU.

### Optimizer names for comparisons

Use **Staged Bayes** for the original optimizer and **KITE** (Kernel
Improvement through Tuning and Expansion) for the gradient-based lineage.
These are reporting labels. Keep the original configuration keys, study
IDs and source revisions when reproducing a run.

| Report label | Historical reference | Defining change |
|---|---|---|
| Staged Bayes | Original G1 `control` | Staged random search followed by recentered Bayesian rounds |
| KITE Alpha | G1 | Sobol starts and gradient-based SLSQP refinement |
| KITE Beta | G3 | Screen and admit new kernel terms, then refine the mixture jointly |
| KITE Gamma | G4-H20 + M4a (A0) | Hybrid Adam–SLSQP refinement with adaptive distance selection |
| KITE 0.5 | A6 | Calibrate Adam steps separately for weights and continuous parameters |
| KITE 1.0 | A6 + S2 + E4 with low-gain stopping | Screen more block–distance pairs, prune trial weights below 1e-12 and stop on small CV gains |
| KITE 1.1 | KITE 1.0 with optional F4 clipping | Cap standardized values per descriptor when `clip_sigma` is set |

Report distance storage separately, for example **KITE 1.0 / standard**
(float64), **KITE 1.0 / offload** (M1, float64 with CPU offloading) or
**KITE 1.0 / compact** (M2, float32 CV distance storage with float64
kernel arithmetic and solves). Here M1 and M2 refer to memory experiments.
The H20 metric strategies named `m1` and `m2` are independent settings.

### Time-matched gradient searches

Set `search.paired_optimizer` to `"control"` and then
`"g1"` in otherwise identical structured runs with sibling outputs such as
`task/control/seed_1` and `task/g1/seed_1`. Omit the field for ordinary runs.
Run both on the same device in one allocation. G1 checks the resolved protocol
(excluding run name, output and arm), host, Slurm job and visible devices.
It takes its budget from the completed control's
`search_summary.json` under `settings.search_timing`. The synchronized wall
clock covers the optimizer and CV, including host overhead. It excludes
warmup, cache construction, bandwidth prior, refit and held-out evaluation.
The last evaluation may finish past the deadline. Check actual seconds for
both arms and the stop reason when comparing runs.

Paired searches accept `standard` and `yeojohnson_bounded_standard` (explicit
`yeojohnson_bounds: [0.0, 2.0]`) with or without a target readout. For strictly
positive targets without a readout, `log_standard` is also supported. Each
fold fits its own transform. The Torch adjoint differentiates the inverse
transform and any per-atom scaling before scoring in original units.

G1 uses the control's legal bounds and bandwidth prior. The random and
Bayesian trial settings describe the control only. G1 screens 96 scrambled
Sobol points (one quarter equally weighted) and chooses eight diverse starts
among the best third. It halves the field to four, two and one, allocating
remaining time in the ratio 64/48/40/30. If the last branch converges early,
it uses remaining starts in screen rank order. SLSQP jointly updates log alpha,
log gammas and simplex weights, including exact zeros. The adjoint solve
reuses each fold's Cholesky factor. The smooth absolute loss uses epsilon
equal to 0.0001 times the fold's training target scale. All selection uses
exact mean validation MAE in original units, including line-search evaluations.

For extreme residuals, KITE evaluates the same smoothed absolute loss
`hypot(error, epsilon) - epsilon` without squaring large values. Near zero
it rationalizes the subtraction. The adjoint normalizes the residual before
multiplying by a large inverse slope. This also covers the exponential tails
at bounded Yeo–Johnson powers 0 and 2. Bounding the power does not bound
the inverse prediction. No predictions are clipped by the loss.

A genuinely nonfinite prediction, loss or derivative rejects the candidate.
The [journal](search-evidence.md) records the reason and fold when known.
A search with no valid Sobol point fails before refinement. G4 still requires
enough valid starts and retains its existing Cholesky retry policy.

The optional `"g1_adaptive"` arm uses the same sibling control. After the Sobol
screen, it sets epsilon separately for each fold to 1% of that fold's MAE at
the best overall screen point, clipped to [1e-12, 1e-6] times the original
training target standard deviation. It freezes epsilon during refinement.
The `g1_smoothing` journal event records the values. The ordinary `"g1"`
arm keeps its original 1e-4 multiplier on the raw target standard deviation.

Set `search.paired_optimizer` to `"g2"` with a sibling `task/g2/seed_1`
output to add family selection while retaining ordinary G1 smoothing.
Leave `kernel_family_cv` disabled and omit `kernel_family_candidates` on all
paired arms. G2 starts from the same 96 Sobol candidates as G1. At the best
screen point, each block in descriptor order tries the four alternative
families from RBF, Laplacian, Matérn 3/2, Matérn 5/2 and rational quadratic.
It tests the two best alternatives at half and double the matched bandwidth.
Only improvements in original-unit CV MAE replace the incumbent. The sweep
and alternate distances use the same search clock as refinement.

The eight starts share the resulting family assignment. G2 rescales gammas
by the new and old distance medians and reevaluates each other start during
refinement. All three continuous parameter groups remain free. Trials with
`rung = -1` identify family comparisons and `family_block` names the block.
Any evaluated candidate can win, including one evaluated before the sweep
ends. Refit and saved inference use the winning `regressor__kernel_types`.

Use `"g25"` and a sibling `task/g25/seed_1` output for G2.5. It screens
up to 96 Sobol candidates through 15% of the control time, then refines
the default families with two G1 rounds through 50%. The family sweep
starts at the best refined point, visits blocks by decreasing weight and
stops at 65%. A partial block can supply the challenger. If families change,
the challenger and default each get up to a quarter of the remaining time
in rung 3. The lower inner-CV MAE wins the remaining time in rung 4.
If no switch helps, the default receives all remaining time. The search
retains the best exact CV result from every phase. Switching rebuilds only
blocks whose distance metric changed, within the same clock. The journal
records `default_refined`, `kernel_family_selected` and, when applicable,
`family_competition`. Phase boundaries can overrun by an in-flight operation.

Use `"g3"` and a sibling `task/g3/seed_1` output for active-set mixtures.
G3 uses G2.5's first half, then two timed rounds of screening and joint
refinement. Each round prunes the mixture and uses one primal and adjoint
solve per fold to score inactive descriptor/family pairs. A direction
transfers a small fraction of the current mixture to one new term at fixed
alpha. The bandwidth starts at the strongest term on the same descriptor
and distance metric, or the median-based prior when there is no such term.
Up to four negative-slope directions enter at zero weight per round.
SLSQP optimizes all active bandwidths, weights and alpha, restarting near
the incumbent if it converges early. Exact inner-CV MAE selects the best
trial across every phase, including the initial default fit.

G3 allows up to 16 terms and retains up to three additional distance
metrics across blocks. It screens resident metrics first and streams
alternates one block at a time. Each screen targets a cutoff 15% of the
total budget before its round ends. The `g3_screen` events record directions
as [slope, descriptor index, family, gamma], additions and pruning.
Pass both `regressor__kernel_blocks` (zero-based descriptor indices, possibly
repeated) and `regressor__kernel_types` from the winning parameters to
`SavedExactModel` as `kernel_blocks` and `kernel_types`. The saved bandwidths
and weights follow this term order. Supply input descriptors in their
original configuration order.

G3 and G4 automatically exclude a descriptor block when every row in the
outer training/CV split is exactly equal in the cache dtype, before any
normalization. They never inspect the held-out rows for this decision.
Even a single varying feature keeps the entire block eligible. An entirely
constant input raises an error. Excluded blocks consume no CV distance
cache, Sobol dimensions or mixture slots and cannot re-enter during screening.
The original descriptor layout remains available to target readouts and
saved models. This changes the search space and can change predictions,
since a constant kernel can act as an intercept.

### G4 convergence searches

Use an output ending in `g4s/seed_1` for
SLSQP. Set these two fields together under `search`. No sibling run is needed.

```json
{
  "paired_optimizer": "g4s",
  "g4_budget": {"starts": 3, "initial_evaluations": 160, "cycles": 4, "cycle_evaluations": 200,
                "low_gain_stopping": true, "prune_trial_weights": false}
}
```

The output parent must match the arm. Other choices for `paired_optimizer`
are `g4a` (projected Adam), `g4l` (L-BFGS-B), and `g4h` (Adam followed by
SLSQP). Adam uses bias-corrected moments (0.9, 0.999), epsilon 1e-8 and
cosine decay to 10% from rates 0.12 for log parameters and 0.025 for
weights. It removes the weight gradient's common offset and projects in
the adaptive diagonal metric. The hybrid spends up to half the local cap
on Adam and starts SLSQP from its best exact CV point. L-BFGS-B optimizes
bounded nonnegative amplitudes, normalizes them to sum to one, and adds
half the squared deviation of the raw sum from one to remove scale ambiguity.
This penalty never enters model selection. All arms allow exact zero weights.

Two further choices use exact repeated expansion starts as a stopping signal.
Set `paired_optimizer` and the output parent to the same arm name.

- `g4h20` (H20) uses one fifth of each local evaluation cap for projected
  Adam (rounded down, minimum one step), then starts SLSQP at Adam's best
  exact CV point. It stops before repeating an expansion start.
- `g4rescue` (H-rescue) uses SLSQP alone until an expansion start repeats.
  Once per fit it uses that cycle for the original half-budget Adam warm-up
  and SLSQP refinement from Adam's best CV point. A further repeat stops
  the fit. The journal records the trigger as `g4_rescue`.

Both reuse an unchanged incumbent's screen, respect the same local caps,
and log `duplicate_stall` separately from convergence. Leave
`alternative_restart` off for these arms. With the example budget H20
uses up to 32 Adam steps per initial start and 40 per expansion, while
the rescue cycle allows up to 100 Adam steps.

Set `search.g4_budget.safeguard_expansion` to `true` to protect H20's first
Adam step when screening adds terms. If the full proposal fails to lower
exact CV MAE, try fractions 0.1 down to 1e-10 along the same feasible segment.
Stop after the first reversal following improvement, or hand off to SLSQP
at the starting point if no fraction improves it. Probes use the existing
Adam evaluation allowance and appear in `g4_expansion_step` journal events.
Initial starts, later steps and duplicate stopping are unchanged. Default off.

Alternatively, set `search.g4_budget.expansion_strategy` for H20. Omit the
field for ordinary H20 (A0). The A-series labels refer to the December 2026
Adam studies. These choices leave initial refinement unchanged
and cannot be combined with `safeguard_expansion`.

| Value | Expansion before SLSQP |
|---|---|
| `small_lr` (A1) | Adam with weight rate 0.000025 and unchanged log-scale rate 0.12. |
| `calibrated` (A2) | Backtrack the first Adam proposal and multiply both rates by the accepted fraction for the rest of the warm-up. |
| `adaptive` (A3) | Backtrack each Adam proposal, retain the reduced multiplier, and grow it by 1.5 after full successes, up to 1. Hand off on failure. |
| `decoupled` (A6) | Calibrate weights first, then all continuous parameters at the accepted point. Use the two independent multipliers for subsequent joint Adam updates. |
| `alternating` (A7) | Alternate weights and continuous parameters. Backtrack each group separately and retain its reduced multiplier. |
| `group_adaptive` (A8) | Cycle through weights, log ridge, log bandwidths and any power exponents. Backtrack independently and grow only the successful group's multiplier by 1.5 after a full step, up to 1. |
| `decoupled_powers` (A9a) | Calibrate weights, then log ridge and log bandwidths together, then any power exponents. Continue with joint updates using the calibrated multipliers. |
| `decoupled_groups` (A9b) | Calibrate weights, log ridge, log bandwidths and any power exponents separately, then update jointly using those multipliers. |
| `direct` (A4) | Start SLSQP immediately at the screened incumbent. |
| `directional` (A5) | Move up to 10% of incumbent mass to new terms in proportion to the magnitudes of their negative screened slopes. Backtrack using safeguarded quadratic interpolation of the smooth objective, selecting the lowest exact CV MAE including the incumbent. |

For A6–A9b, each group keeps separate moments and a separate update count.
A failed line search freezes only that group for this warm-up. When all groups
fail, SLSQP takes over at the best evaluated point. The journal identifies the
group for each probe sequence.

Adam probes count against the usual one-fifth allowance. Directional probes
use at most ten objective-only evaluations and reserve at least one evaluation
for SLSQP. With no admitted terms the directional strategy goes straight to
SLSQP. All methods share the same local cap. The journal records attempted
and accepted fractions in `g4_expansion_step` or `g4_directional`, along with
the usual per-trial CV scores, elapsed time and evaluation counts.

**Screening experiments.** With H20, M4a, decoupled Adam and default admission
and refinement, set `search.g4_budget.screening_strategy` to one of the values
below. Omit it to keep A6. All strategies retain the 16-term limit and up to four
admissions per expansion.

| Value | Screening change from A6 |
|---|---|
| `s1` | Allow five additional block/distance pairs instead of three. |
| `s2` | Allow eight additional block/distance pairs. |
| `s2b2` | Combine S2’s eight additional pairs with B2’s independent second bandwidth. |
| `b2` | Allow a second term on the same block, metric and radial family. Probe 0.1 and 10 times the live gamma, keeping the current power exponent for the probe. Inactive families keep A6's single initial gamma. |
| `b3` | Apply B2 and also screen each inactive family at 0.1, 1 and 10 times its usual initial gamma. |

B2, S2+B2 and B3 share the existing distance matrices and fold adjoints. Gamma
probes are clipped to the legal range and deduplicated. At most one new
scale per block/metric/family enters in a round, using the most negative
slope. Both scales can subsequently move independently, including their
power exponents. A pruned term frees its slot. The `g3_screen` journal
records all screened directions, the metric limit and the initial gammas
in admission order. The additional probes require kernel contractions
without additional factorizations during screening.

**Refinement experiments.** For H20 with `"expansion_strategy": "decoupled"`
and no admission override, set `search.g4_budget.refinement_strategy` to one
of the following values. Omit the field for the unchanged A6 control.

| Value | Change from A6 |
|---|---|
| `r1a` | Subtract the mean weight derivative before returning the SLSQP Jacobian. This preserves derivatives in every feasible direction. |
| `r1b` | Apply R1a and solve in coordinates `x = start + D*z`. Each diagonal scale is the inverse square root of the RMS gradient measured during that Adam warm-up, with RMS clipped to [0.01, 1e6]. Transform the bounds, simplex constraint and derivatives consistently. |
| `r2` | After an early SLSQP exit, check the best local CV point. Above the projected-gradient tolerance, backtrack along a projected gradient step for up to 12 trials, shrinking by 0.2. Restart SLSQP on improvement in both smooth loss and exact CV MAE. Allow at most two recoveries within the same local cap. |
| `r3` | Keep the initial CV winner and the distinct refined start minimizing MAE divided by one plus the total variation distance between their descriptor weight vectors. Split each of the first two cycle budgets equally between the branches, then continue only the global CV winner. Identical mixtures fall back to A6. |

R1a and R1b apply to initial and expansion refinements. Diagnostics always
use the original coordinates. R3 needs at least three cycles and an even
per-cycle cap of at least four. It retains one distance bank and rebuilds
missing alternate metrics when switching branches. The two extra screens
count toward objective and gradient totals outside the local evaluation
caps. All four variants select a single model by exact inner CV MAE.

**Curvature-aware admission.** For H20, set `search.g4_budget.admission_strategy`
to `"c1a"` or `"c1b"` alongside `"expansion_strategy": "calibrated"` for the
A2 comparison. Omitting the admission option preserves slope ranking.
Both variants probe up to eight eligible negative slopes per fresh expansion.
For smoothed CV loss L and slope g, transfer `clip(0.01 L / |g|, 1e-12, 0.01)`
of the incumbent mixture to the candidate at fixed ridge and bandwidths.
Fit a quadratic from L, g and this probe. Rank by predicted reduction at the
minimum bounded to four probe widths. For nonpositive or numerically unresolved
curvature, use only observed improvement. Failed factorizations exclude the
candidate. If geometry limits block shortlisted terms, fill remaining slots in
original slope order at zero weight.

C1a starts newly admitted terms at zero. C1b caps their combined proposed mass
at 10%, then tests fractions 1, 0.1, 0.01 and 0.001. It keeps the lowest exact
CV MAE including the unchanged mixture, which wins ties. C1b cannot be combined
with directional initialization. The `g4_admission` event records probes,
ranking estimates, joint steps and initial weights. Probes count toward
`objective_evaluations` and `admission_probes` outside the local refinement
caps. They only guide screening. The optimizer evaluates the selected start
as a normal trial. Reused screens and the final diagnostic screen add no probes.

G4 scores 96 seeded Sobol points, refines 2–8 diverse starts independently,
then reopens the best exact CV solution for each G3-style mixture expansion.
Each local call ends on solver termination or its evaluation ceiling. Line
searches reuse fold vectors and defer gradient contractions until requested.
The example caps the main search at **1,376 trial slots**
(`96 + 3 × 160 + 4 × 200`). Up to four fresh screens bring the objective
count to 1,380 before optional admission probes. Enabling the final diagnostic
screen raises this ceiling to 1,381. Rejected candidates consume
slots without producing scored trials. Each CV evaluation uses the configured
inner folds. See [G4 journal counters](../docs/search-evidence.md#g4-and-h20-journals)
for how to reconcile the totals.

The Torch gradient search skips exactly zero-weight terms when building
training and validation kernels. Their bandwidth derivatives are zero.
The weight derivative still needs the term so the optimizer can reactivate
it. During local refinement, tiny positive weights stay active by default.
Set `search.g4_budget.prune_trial_weights` to `true` to round weights strictly
below `1e-12` to zero and renormalize each local trial before scoring.
The journal records the evaluated weights. Terms retain their optimizer
coordinates and weight derivatives until the next screen. Additive
Torch refits and predictions skip zero terms. Product models retain bases
needed by interactions.

Before each fresh G3 or G4 screen and before final refitting, the search
removes weights strictly below `1e-12` and renormalizes the retained terms.
Pruned families can re-enter at zero weight in the same screen. A shared
distance stays resident while a survivor uses it. Unused alternate distances
are released and K1 moves unused base distances to host memory. The shared
Cholesky factor keeps the same dimensions. Each `g3_screen` records the
threshold, removed count and removed mass. CV scores and trial history
describe the original evaluations. The selected parameters and saved model
use the compact mixture without an extra CV evaluation.

For G4 only, add `"search_profile": true` to the existing `reporting` object
to collect `settings.search_timing.profile` in `search_summary.json`.
Profiling defaults to off. The profile reports calls and seconds for kernel
assembly, Cholesky, primal and adjoint solves, and gradient contractions
using CUDA stream events or a CPU performance counter. `screen_inclusive`
includes the phases inside each fresh expansion screen, so summing all
timings double-counts work. Initial distance caching is timed separately
in `run_metrics.json`. The `terms` counters count executed and skipped
forward terms and bandwidth derivatives once per matrix (training and
validation per fold). They exclude inactive-family probes and do not
measure wall-time savings.

#### Reusing staged G4 distances

The `kite-1.2` template sets `search.g4_budget.screening_cache_bytes`
to `6442450944` (6 GiB) and `screening_cache_across_cycles` to `true`.
A cache hit can avoid repeating fold preprocessing and distance construction.
Admission copies the selected geometry into the active set. Subsequent
screens reuse distances and fold medians while recomputing slopes at
the current incumbent. The store is released before any final rescore.

| Override on a 1.2 template | Effect |
|---|---|
| `--set search.g4_budget.screening_cache_bytes=67108864` | Retain up to 64 MiB per search across cycles. |
| `--set search.g4_budget.screening_cache_bytes=268435456` | Use the earlier 256 MiB development cap per search. |
| `--set search.g4_budget.screening_cache_bytes=3221225472` | Cap retained host distances at 3 GiB per search. |
| `--set search.g4_budget.screening_cache_bytes=12884901888` | Test a 12 GiB cap per search on a larger working set. |
| `--set search.g4_budget.screening_cache_by_fold=true` | Experimentally retain individual folds at the selected byte limit. |
| `--set 'search.g4_budget.screening_cache_policy="fixed"'` | Keep the first entries that fit and stream the rest without evicting retained distances. |
| `--set search.g4_budget.screening_cache_bytes=0` | Disable both admission and cross-cycle reuse. |
| `--set search.g4_budget.screening_cache_across_cycles=false` | Reuse through admission only, then drop the retained entries after each screen. |

Use the same fields in JSON or pass overrides to `kite.py run`, `validate`
or `resolve`. An explicit zero overrides both switches and the
resolved configuration omits all inactive cache fields. Configurations that
omit these fields, including the released 1.0 and 1.1 presets, keep reuse
disabled. For a custom configuration, provide a positive byte limit to
enable admission reuse and set the lifetime switch to true for reuse
across cycles. The cache grows on demand. Multiple concurrent searches each have their own limit.

By default an entry holds one descriptor and metric across all ordered folds,
including train/train panels, validation/train distances and bandwidth
medians. Sibling radial profiles share those distances. Production builds,
preprocessing and precision are fixed for one search. Full-precision retries
and the final refit bypass the store. The limit covers retained tensor
payloads. It excludes the active set, the current streamed alternate, Python
metadata, allocator overhead and solver workspaces. Entries larger than the
limit bypass storage. By default the least recently used entries go first
(`screening_cache_policy=lru`).

For repeated scans that overflow the cache, try the experimental fixed
policy at a matched limit. For example, append both overrides to a
`kite.py run` command for a 3 GiB whole-geometry cache.

```sh
--set search.g4_budget.screening_cache_bytes=3221225472 --set 'search.g4_budget.screening_cache_policy="fixed"'
```

Each miss is still scored in order. An entry that fits the cap but exceeds
the remaining space is used transiently. It may need rebuilding at admission.
Fixed retention respects the same fold and lifetime settings as LRU.
Its `distances` journal adds `policy="fixed"` and `bypassed` (skipped insertions
due to occupied space, excluding oversized entries). Zero bytes disables
retention and resets the policy to LRU.

With `screening_cache_by_fold`, each ordered split has its own entry
and median. A request reads all available folds before inserting any
misses. Screening builds only missing folds. Admission builds missing
folds directly for the active set and preserves the incumbent's split
and target metadata. This can help when only part of a geometry fits.
Scanning many descriptors may still evict every fold before reuse.

With reuse or `reporting.search_profile`, each fresh G4 `g3_screen` in
`search_history.jsonl` includes `distances`. A build is a geometry request
that builds at least one fold, including probes, restoration and admission. Rebuilds
are the subset previously built in this search. `fold_builds` counts the
individual fold pairs. `admission_hits` counts avoided builds including
temporary probes and restores. `screen_hits` counts geometries reused for
slope calculations. Both hit counts require complete reuse. Compare
`screen_fold_hits`, `admission_fold_hits`, `fold_builds` and `fold_rebuilds`
for the actual work saved, including partial hits. Screen diagnostics
report the corresponding hits as `staged_folds` and `promotion_folds`.
The `by_fold` flag identifies the unit of eviction and oversize counts.
The record also gives evictions, oversized
entries, the byte limit, peak and ending retained bytes, host wall seconds,
and distance payload bytes copied to stage (`d2h_bytes`) and score or
promote (`h2d_bytes`) alternates. These counters exclude descriptor inputs,
active-set migrations and solver traffic. See the memory profile for base
and validation migrations. Use synchronized search and full-run timings
for comparisons.

#### Optional H20 distance strategies

Set `search.paired_optimizer` to `"g4h20"` and add one strategy to the
existing budget. Omitting the strategy preserves the historical search.

```json
{
  "starts": 3, "initial_evaluations": 160, "cycles": 4, "cycle_evaluations": 200,
  "metric_strategy": "m4c",
  "wasserstein_channels": {"block1": 1, "block2": 1, "block3": 1, "block4": 2}
}
```

* `m1` starts Gaussian terms at Euclidean power 2 and learns each power
  in [1, 2] during refinement of exp(−γ‖x−y‖₂ᵖ). Laplacian terms keep L1.
* `m2` screens Gaussian, exponential, Matérn 3/2 and 5/2, and rational
  quadratic profiles on both Euclidean distance and the square root of L1.
  The Gaussian on the latter gives the original Laplacian kernel.
* `m3` adds chord distance on unit-normalized raw vectors (zero stays zero),
  Mahalanobis on training-fold standardized features with 10% covariance
  shrinkage toward identity, and square-root Wasserstein-1 on explicitly
  eligible blocks. M3 requires standard scaling without PCA. List only
  descriptors with nonnegative, equally spaced bins in `wasserstein_channels`.
  Each contiguous channel is normalized independently. Distances sum the L1
  differences of survival functions in bin units. An empty channel places
  unit mass one bin before the grid. Omit this mapping for M1, M2 and M4a.
* `m4a` learns independent powers in [1, 2] for Euclidean and shrinkage
  Mahalanobis terms. Both distances also support Matérn 3/2, Matérn 5/2
  and rational quadratic. Only Laplacian uses L1.
* `m4c` extends M4a with M3's cosine chord and eligible Wasserstein
  candidates. Both M4 strategies require standard scaling without PCA.

Torch distance caches and exact refits recompute cancellation-prone Euclidean
distances by direct subtraction and set self-distances to zero. A failed CV
Cholesky factorization consumes one G4 evaluation and produces a
`g4_rejected` event. The search can continue with valid candidates.
Final refit failures still stop the run.

The screen shares distances across radial profiles, retains at most three
additional block/metric caches and caps the mixture at 16 terms. The budget
limits objective evaluations. Screening time varies by strategy. Fitted
kernel names encode the metric or continuous power for prediction.

Set `search.g4_budget.alternative_restart` to `true` for one alternative
restart per fit. The default is off for historical comparisons. If an
expansion repeats its ordered blocks, families, log parameters and weights,
reuse the existing cycle allowance for a seeded perturbation. Perturb log
alpha and bandwidths by a unit normal step reflected inward at a boundary
and clipped to bounds, and blend 10% uniform mass into the weights.
An unchanged incumbent reuses its screen. A further duplicate stops as
`duplicate_stall` unless convergence already passed. The `g4_restart`
event records both points. Neither the cycle nor evaluation cap increases.

By default, after at least two completed expansion cycles, G4 stops before
the next screen if the latest reduction in best inner-CV MAE is below 0.25%
or each of the last two reductions is below 0.50%. Each reduction is relative
to the best MAE entering that cycle. The stop reason is `low_gain`.
Set `search.g4_budget.low_gain_stopping` to `false` to disable this rule.
The default ceiling is four cycles. Duplicate detection can still stop earlier.

At the start of each cycle, divide the smoothed
gradient and screened directional derivatives by the incumbent CV MAE
(floor 1e-15). Check the infinity norm of the feasible unit gradient step in
log parameters and simplex weights (at most 1e-4), the lowest screened
relative slope (at least -1e-4), and the previous two fractional reductions
in best exact CV MAE (both below 0.001). Missing directions at capacity
cannot certify convergence. These are local diagnostics at sampled bandwidths.
The history records `g4_check`, `g4_local_end`, `g4_gradient`, and `g4_end`
with search seconds, cumulative evaluations and stop reasons. Each fresh screen
counts as one objective and gradient evaluation. A reused screen adds neither. A trial records counters
before its optional subsequent Jacobian. By default the last refinement
ends with `cycle_limit`. Set `search.g4_budget.final_diagnostic_screen`
to `true` to check the incumbent for convergence at the cycle limit or
when the low-gain rule fires.
The check can report `converged` and leaves the selected model intact.
Compare time to accuracy using only exact inner-CV trials.

For per-cycle distance costs and the last check on the winning trial, set
`reporting.screening_diagnostics=true` in a G4 run. It defaults to false
and is omitted from canonical JSON when disabled. This switch observes the
existing screens. The [journal guide](search-evidence.md#screening-diagnostics)
explains the counters and the separate final-screen option.

Use one named target, a fixed seed, original-space negative MAE, float64
exact PyTorch KRR, device or `device_packed` caching and additive RBF or
Laplacian starting kernels. The [target options](#time-matched-gradient-searches)
also apply to G4. Paired searches exclude separate staged family selection,
linear baselines, products and kernel-contribution reruns.

### Staged kernel family selection

With cached exact KRR, `"kernel_family_cv": true`
in `search` still compares only RBF and Laplacian by default. To expand the
search, include every starting kernel and at least two distinct choices.

```json
{
  "search": {
    "kernel_family_cv": true,
    "kernel_family_candidates": ["rbf", "laplacian", "matern32", "matern52", "rational_quadratic"],
    "bayesian": {"trials": 200}
  }
}
```

After the random stages, visit descriptors once in order. Compare each
alternative in the full composite model against the same incumbent for that
block. Try 0.5, 1 and 2 times its gamma, rescaled by the ratio of training-fold
median-distance prior centers when switching metrics. Keep the best strict
inner-CV improvement before visiting the next block. This greedy sweep can
miss joint improvements and depends on the starting assignment and order.

The sweep reserves `3 × descriptors × (families − 1)` Bayesian trial slots.
Eight blocks and five choices use 96 of 200 slots, leaving 104 for joint
continuous refinement. Leave at least one trial per Bayesian round. Only
the incumbent distances and one alternate metric for the current block are
needed. Observations from different assignments are excluded from Bayesian
warm starts. The final fit uses the best CV result across all stages. Pass the
fitted `best_params.regressor__kernel_types` from `run_metrics.json` as
`kernel_types` for saved-model prediction.

#### Adaptive family schedules

For additive exact KRR with five families, set `search.family_schedule` to
interleave family selection with continuous refinement. Omit it to preserve
the single sweep above. This example shows strategy A for eight descriptors.

```json
{
  "search": {
    "kernel_family_cv": true,
    "kernel_family_candidates": ["rbf", "laplacian", "matern32", "matern52", "rational_quadratic"],
    "random": {"stage1": 200, "stage2": 200, "stage3": 0},
    "family_schedule": {"mode": "alternating", "first_trials": 80, "revisit_blocks": 4},
    "bayesian": {"trials": 250, "rounds": 4, "patience": null, "timeout": null}
  }
}
```

Each visit scores all four alternatives at the rescaled gamma, then scores
the two highest-ranked alternatives at half and twice that gamma. Accept only
a strict CV improvement, including the four center scores in the comparison.
Each visit consumes eight slots from `bayesian.trials`. Use four rounds,
no timeout or patience, and zero stage 3 trials for fixed evaluation counts.

| Schedule | Random stages 1 + 2 | Bayesian slots | First trials | Revisit blocks | Continuous rounds |
| --- | --- | --- | --- | --- | --- |
| A alternating | 200 + 200 | 250 | 80 | 4 | 40, 40, 37, 37 |
| B alternating | 150 + 100 | 400 | 150 | omit | 75, 75, 61, 61 |
| C multistart | 200 + 150 | 300 | 50 | omit | 50, 50, 36, 36 |

In `alternating` mode, sweep all blocks, spend `first_trials` over two
rounds, revisit blocks and spend the remaining continuous budget over two
rounds. When `revisit_blocks` is omitted, revisit all in descriptor order.
Otherwise rank by the maximum absolute log change in gamma or weight since
the first sweep, breaking ties by descriptor order.

In `multistart` mode, take the best stage 1 candidate and successively
maximize minimum Euclidean distance in log alpha and log gammas within the
best decile of valid trials (at least three). Divide stage 2 evenly across
these three centers. Rank each branch by its better score across the center
and its local trials. Sweep all blocks for each of the two leading branches
independently and give each one `first_trials` round. Give the better branch
the final two rounds. Branches share one live distance cache. Only matching
family assignments can supply warm starts. The journal records branch
choices, sweeps and all scored trials in execution order.

JSON `kernel_products` uses descriptor IDs, so reordering
the descriptor list does not silently change the product definitions. The default
`[]` preserves additive-only behavior. For four descriptors named `a`, `b`, `c`,
and `d`, set:

```json
"kernel_products": [["a", "b"], ["c", "d"]]
```

The resulting kernel is

```text
K = w0*K0 + w1*K1 + w2*K2 + w3*K3 + w4*(K0*K1) + w5*(K2*K3)
```

Products use the **unweighted** base kernels. Their weights are independent of
the additive weights: setting `w0 = 0` does not disable `K0*K1`. Factors reuse
the base kernels' bandwidths, kernel types, and fold-fitted preprocessing.
Products may have more than two factors (`["a", "b", "c"]`) or repeated factors
(`["a", "a"]` for `Ka**2`). Unknown descriptor IDs, single-factor products, and duplicate
products (including reordered duplicates) are rejected.

For direct Python use, both `CompositeKRREstimator` and
`CompositeNystromKRREstimator` accept:

```python
kernel_types=["rbf", "laplacian"]
kernel_products=[[0, 1]]
gammas=[0.1, 0.2]                 # one per base descriptor
kernel_weights=[0.2, 0.3, 0.5]    # base weights first, then product weights
```

`kernel_weights=None` gives every term weight 1; `normalize_kernel_weights=True`
normalizes **all** additive and product weights together. Weights must be finite
and non-negative. The low-level `CompositeKRR` and `CompositeTorchKRR` classes
keep additive weights in `KernelComponent` and accept `kernel_products` plus
`product_weights` (defaulting to 1 per product).

All random-search stages and Bayesian search tune one weight per term and one
gamma per base descriptor. Stage 1 uses equal weights over all terms. Saved
`kernel_weights.npy` follows the ordering above, while `gammas.npy` remains in
descriptor order. The product definition is retained in the saved configuration.
Contribution analysis still measures descriptor removal: dropping a descriptor
also removes every product containing it, and retained products are remapped
to the subset's descriptor indices.

Exact fitting, prediction, cached CV, and streamed Nyström support products on
NumPy and optional PyTorch backends. Select `execution.backend = "pytorch"` and
`execution.torch.device = "cuda"` for GPU execution with a suitable
Torch installation. An explicit `device = "cuda"` request fails if CUDA is
unavailable, including when `devices = "auto"` selects the GPU list. Use
`device = "auto"` to permit CPU fallback. Products need no additional descriptor loads or distance
matrices. Each base kernel is exponentiated once per matrix assembly/candidate
and reused; only factors needed by products are retained. This trades temporary
kernel memory for reuse. Prediction/Nyström row batches and Torch candidate
batches bound that temporary memory. Exact training still uses dense matrices.

For exact PyTorch CV, set `execution.distance_cache.storage` to `"device_packed"`
to keep distances on the scoring device and store only one copy of matching
off-diagonal panels in each training matrix. Validation and asymmetric matrices
stay dense. Additive CV scoring combines matching packed blocks at the configured
precision and expands the combined kernel once per candidate batch for the dense
solve. Product kernels and mixed layouts expand each packed descriptor as needed.

G4 (including H20) uses K1 by default with `device_packed` storage. The
resolved configuration records `"memory_options": ["active_set"]`. Omitting
the field or setting it to null selects the default. An explicit list replaces
the default. Use `"memory_options": []` to reproduce the original resident
cache with the current engine. Already frozen plans use their original source.
K2 and K4 remain opt-in. For example, a
combined run uses these settings in a structured configuration (merge with the
existing execution and reporting fields).

```json
{
  "execution": {
    "distance_cache": {
      "storage": "device_packed",
      "memory_options": ["active_set", "stream_validation", "tiled"]
    }
  },
  "reporting": {"memory_profile": true, "search_profile": true}
}
```

* K1 (`active_set`) moves inactive base distances to CPU at expansion boundaries,
  screens them on demand and restores admitted geometries before refinement.
  The initial search still uses the entire base cache.
* K2 (`stream_validation`) stores validation distances in pinned CPU RAM and
  streams row slabs for forward and gradient calculations. Budget host memory
  and PCIe time for all folds and admitted metrics.
* K4 (`tiled`) constructs 512-row packed panels directly, samples bandwidths
  in dense index order, contracts derivatives in tiles and reuses the symmetric
  training Gram allocation for the Cholesky output. Solver scratch is backend
  dependent. These remain exact float64 solves. Tiling can change rounding,
  which may change the optimizer trajectory.

For packed G4, two additional CV memory experiments are available.

* M1 uses `execution.distance_cache.resident_cache_gib` with `active_set`.
  For example, `26.6` sets a soft 26.6 GiB budget for active distances across
  folds. Training distances stay on the GPU. At expansion boundaries, the
  most frequently used validation geometries take priority. Excess validation
  matrices move to pinned host memory and return one matrix at a time during
  scoring and differentiation. Allow headroom for initial construction,
  transient admissions, screening, staging and solver workspace. The training
  cache alone may exceed the budget. Omit `stream_validation` with this policy.
* M2 uses `execution.distance_cache.memory_options = ["active_set", "float32_storage"]`.
  Distances are computed in float64, stored in float32 and promoted for radial
  evaluation and differentiation. This quantizes the CV inputs and can change
  conditioning and search trajectories. Use float64 execution for the solve
  and final refit.

For compact H20 with float64 computation, append one of these strings to
M2's `memory_options` list to isolate each precision experiment.

| Option | Study | Behavior |
|---|---|---|
| `fp64_prior` | M2a | Save each training-distance median before casting, including alternate metric probes. |
| `fp64_retry` | M2b | On a Cholesky failure, rebuild all folds from original features one at a time and retry that candidate once in float64. A successful retry supplies its own gradient. |
| `fp64_finish` | M2c | After compact search stops, release its cache, rebuild the surviving geometries and run one additional float64 SLSQP pass capped by `cycle_evaluations`, including incumbent rescoring. |

M2b retains the original candidate budget. Its additional attempts appear in
`fp64_retries` and successful recoveries in `g4_fp64_recovered`. M2c selects
only from the final `_FP64` stage. Its journal retains the compact trajectory
and records the transition and polishing cost in `g4_fp64_start` and
`g4_fp64_end`. The full-precision mixture may require more VRAM than M2.

`reporting.memory_profile` records
CUDA allocated and reserved peaks in `run_metrics.json` under `runtime.cv_memory`,
including the cache, bandwidth, Sobol, local refinement, screening, refit and
evaluation intervals, plus transfer counters and a pre-expansion size estimate.
It resets CUDA allocator peak counters between intervals and retains their
maximum in `runtime.gpus`. Use an isolated process per fit. These are PyTorch
allocator measurements, excluding other processes and driver overhead.
`reporting.search_profile` separately records operation timings in the search
summary. The general host-storage mode below does not support paired G4.

Exact PyTorch cross-validation keeps fold distances on the scoring device by
default. When those caches strain VRAM, set `execution.distance_cache.storage`
to `"host"`. The engine computes each block on the selected device, keeps the
distances in CPU RAM at the configured precision, and transfers each block back
when assembling a kernel. Every candidate batch reuses that transfer across its
candidates. Budget host RAM for all folds and allow for the additional transfer
time. The dense training kernel, Cholesky factor and any product factors still
use device memory.

Run the regression checks with `.venv/bin/python -m unittest discover -v`.
The optional Torch parity test runs on CPU and also CUDA when available; it is
skipped when Torch is absent.

## Fold-fitted linear baseline

Set `model.linear_baseline` to a descriptor ID (for example `"counts"`) to fit
an affine baseline on that block and train exact KRR on its residuals. For
molecular energies, an element-count block can represent a composition
baseline with only a few features. The designated descriptor remains a base
kernel too, with its weight tuned normally.

The baseline uses the raw designated block and centered least squares with an
intercept. It is fitted separately on each CV training fold, after that fold's
target transformation. Validation predictions add its baseline before inverting
the target transformation. The final model refits the baseline on the full
outer-training pool. Held-out labels never enter either fit. NumPy, PyTorch,
cached scoring, scalar targets, and multi-output targets use the same rule.

The default `null` retains existing behavior. Nyström and kernel-contribution
ablations currently reject non-null baselines. Completed runs preserve
`linear_baseline_coefficients.npy` and `linear_baseline_intercept.npy`, in the
transformed target units, with their checksums in `run_metrics.json`.
The direct `CompositeKRREstimator` API accepts `linear_baseline="counts"` too.

## Multi-target learning

Targets may be scalar or multi-output. A `.npy` target file can have shape
`(n_samples,)`, `(n_samples, n_targets)`, or a higher-dimensional shape whose
axes after the first sample axis are flattened into target columns. For `.npz`
targets, `target.name` may be one key containing a target vector/matrix, or a list of
keys whose target columns are concatenated.

The default `model.mtl_mode="shared_kernel"` uses one composite input kernel and
one ridge penalty. At fixed hyperparameters, each target's predictions depend
only on its own training labels.

```text
dual_coef = solve(K + alpha * I, Y)
Y_pred = K_eval @ dual_coef
```

Set `model.mtl_mode="coupled"` to let related properties contribute directly to
each other's predictions. From the engine directory, the same switch is available
on the command line. Set a distinct output directory for each comparison run.

```bash
.venv/bin/python main.py --config qm7b-pair.json --mtl-mode coupled
```

For example, these fields in a run configuration select two named arrays from
a target NPZ and give their standardized errors equal weight in CV.

```json
{
  "target": {"path": "qm7b-orbitals.npz", "name": ["ks-homo", "gw-homo"], "normalization": "standard"},
  "model": {"mtl_mode": "coupled"},
  "search": {"target_space": "transformed", "task_couplings": [0, 0.25, 0.5, 0.75, 1]}
}
```

Coupled mode uses the task kernel `B = (1 − ρ) I + ρ R`. The identity term
gives each target its own fitted component. The shared component uses the
correlation matrix `R` of the transformed training targets, or their residuals
when an affine baseline is enabled. Positive and negative correlations allow
transfer in either direction. A constant training target has zero correlation
with the other targets. With `ρ = 0` the model reproduces the shared-kernel fit
at the same input hyperparameters.

The existing search first selects the input-kernel weights, bandwidths and
ridge penalty. A final inner-CV stage holds those fixed and tries each strength
on the same folds, estimating `R` separately on each fold's training rows.
The example shows the default grid. A custom grid accepts distinct values in
`[0, 1]` and must include zero. Ties favor weaker coupling. The winning model
refits on the full outer-training pool. A scalar target uses zero coupling.
The search history records the fold scores for each strength, and
`run_metrics.json` records the selected strength and final matrix in target-name
order under `multi_target`. Use separately tuned single-target runs on the same
splits to measure the benefit against independent model selection.

Exact and Nyström models support coupling with NumPy and PyTorch, including
cached CV. For a fixed-strength fit through the estimator API, pass
`task_coupling=ρ` to `CompositeKRREstimator` or `CompositeNystromKRREstimator`.

Feature preprocessing and target transforms (including a separate standard
scaling mean/scale for each target column) are fitted on each CV training fold.
Search scores use sklearn's default multi-output aggregation for the selected
metric. `search.target_space="original"` preserves scoring in original target
units. `search.target_space="transformed"` scores after the target transform
fitted on that fold's training rows, on cached NumPy/Torch and uncached sklearn
paths. With `target.normalization="standard"` this gives equally weighted
standardized per-target errors, so heterogeneous physical units do not dominate
a shared-kernel multi-target objective. Neither validation nor test targets are
used to fit those transformations.

Held-out reporting always logs aggregate MAE/RMSE plus per-target MAE/RMSE in
original units. `run_metrics.json` stores `target_names`, `n_targets`,
`target_mae`, and `target_rmse` in identical column order. For NPY multi-output
targets, `target.name` can be a list with one label per column; NPZ key labels
are expanded when a key contains multiple columns. The metrics record the
`scoring_target_space` and `cv_objective_error`; transformed MAE selection is
stored as `cv_transformed_mae`, while `cv_mae` is reserved for original-unit MAE.
Aggregate RMSE is the arithmetic mean of the per-target RMSEs, matching
`neg_root_mean_squared_error` during search. It is not the square root of a
pooled MSE across targets. Scalar-target results are unchanged. Multi-target
reports produced before this correction used the pooled definition; compare
them only after recomputing RMSE from their saved predictions and true targets.
When `split.stratify = true`, multi-output targets are reduced to the first principal
direction of standardized target columns for split stratification.

### Large held-out complements

NPY descriptors and targets are loaded with read-only memory mapping. Only the
training/CV pool is materialized during search. Final evaluation loads,
preprocesses, and predicts at most `execution.prediction_batch_size` rows at a
time (default 2048), on both NumPy and PyTorch. This outer row limit also bounds
feature preprocessing, while `execution.torch.predict_batch_size` independently
bounds Torch kernel construction. Exact training still uses dense matrices.

Every held-out row is saved in `y_predictions.npy` and `y_true.npy`, in
`test_idx.npy` order. MAE, RMSE, their per-target values, and absolute-error
standard deviation are accumulated in float64 over the complete test set.
If `reporting.render_plots` is enabled, diagnostic scatter and histogram plots use at most `reporting.plot_max_samples`
evenly spaced test rows (default 20000); sampled plots are labeled. The metric,
prediction, and plot row counts are recorded in `run_metrics.json`. NPZ targets
cannot be memory-mapped and are still loaded in memory.

Compressed banks can use a JSON shard manifest as a descriptor `path`, with
`archive_key` selecting a stored component or a virtual concatenation. All
component kernels may reference the same manifest and NPZ parts, so no combined
NPY or duplicate component banks are required. A manifest has this structure:

```json
{
  "schema_version": 1,
  "arrays": {
    "component_0_data": {"shape": [10000, 80], "dtype": "float64"},
    "component_1_data": {"shape": [10000, 120], "dtype": "float64"},
    "combined": {"shape": [10000, 200], "dtype": "float64",
                 "source_keys": ["component_0_data", "component_1_data"]}
  },
  "parts": [
    {"path": "part-00000.npz", "start": 0, "stop": 10000,
     "sha256": "<SHA-256 of these exact compressed archive bytes>"}
  ]
}
```

Part paths are relative to the manifest. Parts must cover the sample axis in
order without gaps or overlaps. Stored arrays match the declared dtype and
feature shape; virtual concatenation flattens and joins only the selected rows.
Rows may be requested in any order, including repeated indices. The loader
verifies each accessed part's SHA-256 and caches one decompressed part, shared
across component views. Gathering multiple blocks from one manifest visits each
selected part once, reads the union of required stored keys, and scatters rows
back into the requested order. Component views and virtual concatenations share
that traversal. Random training rows can still touch most parts of a bank;
grouping avoids a separate archive traversal for each component. It refuses
implicit conversion of the full bank.
Keep shards small enough that one decompressed part fits in memory.

`run_metrics.json` records the selected key, shape, dtype, manifest SHA-256,
and complete manifest including part checksums and any additional generation
metadata. An original generator artifact record retained in `generated_record`
describes the original generation archive, while a repacked component-only
archive must have its own distinct `storage_record` and part SHA-256. These
records must not claim that a repacked archive has the original bytes checksum.

## Nyström backend

Set `model.backend` to `"nystrom"` in your JSON config to use an approximate streamed
Nyström KRR backend instead of exact dense KRR. The exact backend remains the
default.

Important knobs:

```json
"model": {
  "backend": "nystrom",
  "nystrom": {"n_landmarks": 4096, "batch_size": 2048}
},
"execution": {"backend": "numpy"}
```

The Nyström backend selects landmarks from each training fold, builds the small
landmark kernel, and streams `N x m` kernel features in row batches. During
hyperparameter search it pre-caches fold-local train-to-landmark,
validation-to-landmark, and landmark-to-landmark distances, so candidates reuse
the same `O(Nm)` cache instead of refitting through sklearn. It avoids
materializing the exact `N x N` training kernel.

## JSON configuration and CLI

### Software and preset identity

Use `.venv/bin/python kite.py --version` for the software version.
`kite.py template` currently starts from `kite-1.2`. Choose a starting
point explicitly when comparing variants.

```bash
.venv/bin/python kite.py template --preset kite-1.2 --output candidate.json
.venv/bin/python kite.py template --preset staged-bayes --output control.json
.venv/bin/python kite.py validate candidate.json --no-check-paths
```

These templates have different example data, devices and budgets. Match
those settings, enable training/CV alignment including the target in both,
and choose distinct output directories before comparing them.

- New templates declare an optional `template_preset`. Edits and overrides
  retain the label. It documents the starting point and never changes search
  behavior. The complete resolved configuration defines the fit.
- The label participates in the config digest. Paired timing comparisons
  exclude it alongside the run name and output directory. Older configs
  omit the field and keep their original serialization. For an older engine
  use the original configuration or generate one with its `krr_cli.py`.
- `runtime.kite` in `run_metrics.json` contains `version`, `template_preset`,
  `source`, `commit` and `dirty`. Local fits record the engine Git revision and
  status before creating output. Frozen fits use the plan's engine commit
  when the executor binds it to the extracted source root. The plan manifest
  provides the file hashes. Unavailable fields are null. A dirty checkout
  needs its local changes retained to reproduce a fit.
- `schema_version` describes the config format. The software version, preset
  and internal optimizer ID such as `g4h20` can evolve independently.
  See the [release guide](../CONTRIBUTING.md#releases).

The following release examples use the original compatibility CLI so they
also work at their historical tags.

### KITE 1.1 release

Use Git tag `kite-1.1` and the [versioned JSON template](../presets/kite-1.1.json).

```bash
.venv/bin/python krr_cli.py template --preset kite-1.1 --output run.json
.venv/bin/python krr_cli.py validate run.json --no-check-paths
```

The 1.1 template uses the [KITE 1.0 search and memory settings](#kite-10-release).
Clipping is disabled by default. Enable it for an individual descriptor by adding
a positive finite `clip_sigma` to its structured configuration, for example
`"clip_sigma": 10.0` with `"normalization": "standard"`. Omit the field or use
`null` to disable it. Each CV fold fits the scaler on its training rows and
applies the cap to both training and validation after standardization. The
final fit uses the same preprocessing rule for training and prediction.
Clipping precedes any spatial transform or PCA.

The F4a and F4b benchmark arms used caps of 5 and 10 respectively on ADED blocks
2–4. Record the capped block IDs and thresholds with the optimizer version when
reporting a run.

### KITE 1.0 release

Use Git tag `kite-1.0` and the [versioned JSON template](../presets/kite-1.0.json).
Generate a copy beside your inputs and edit the copy for your dataset.

```bash
.venv/bin/python krr_cli.py template --preset kite-1.0 --output run.json
.venv/bin/python krr_cli.py validate run.json --no-check-paths
```

The example uses two placeholder blocks, a standard target and an 80/20
split with three inner folds. Replace these with the study's descriptors,
target transform, readout and split. For predefined splits the validation
file supplies the folds. The optimizer inherits the run seed. Give each run
a unique output ending in `g4h20/seed_<seed>`. Match the GPU and worker
settings to the allocation. Run `validate` without `--no-check-paths` once
the inputs are present. `krr_cli.py template` retains Staged Bayes.

The reference search uses exact KRR, original-unit CV MAE, 96 scrambled
Sobol candidates, three starts with up to 160 evaluations each and up to
four expansion cycles of 200 evaluations each. H20 uses projected Adam
followed by SLSQP. M4a, decoupled expansion (A6), wider screening (S2)
and trial pruning below 1e-12 (E4) are enabled. The mixture cap is 16.
After at least two cycles, stop if the latest relative gain is below 0.25%
or both latest gains are below 0.50%. The terminal diagnostic screen is off.
The random and Bayesian fields in the shared schema are inactive for H20.

Record the memory mode with the optimizer version. Standard uses packed
float64 distances and `["active_set"]`. Offload adds a positive
`execution.distance_cache.resident_cache_gib` budget. Compact uses
`["active_set", "float32_storage"]` and can change the search trajectory.
M2a, M2b and M2c remain experimental and are disabled in the preset.
Keep the resolved run JSON and source revision with each result. The tag
versions the optimizer separately from the package and JSON schema.

### General configuration

Run a saved configuration directly:

```bash
.venv/bin/python main.py --config /absolute/path/to/run.json
```

For multi-output regression, `--mtl-mode shared_kernel` or `--mtl-mode coupled`
overrides `model.mtl_mode` for that run. Frozen studies can set the same field in
the configuration or through the generic study override. See
[multi-target learning](#multi-target-learning).

Without `--config`, `main.py` reads the `config.json` beside the script. Importing
`main` does not start a run. The loader never executes Python configurations.

A small complete configuration is:

```json
{
  "schema_version": 1,
  "seed": 12,
  "run_name": "mixed-kernels-n1000",
  "descriptors": [
    {"id": "overlap", "path": "../data/overlap.npy", "kernel": "rbf"},
    {"id": "coulomb", "path": "../data/coulomb.npy", "kernel": "laplacian"}
  ],
  "target": {"path": "../data/energy.npy", "name": "energy"},
  "kernel_products": [["overlap", "coulomb"]],
  "split": {"mode": "random", "n_train": 1000, "n_folds": 5},
  "execution": {"backend": "numpy", "n_jobs": 8, "distance_cache": {"n_jobs": 8}},
  "reporting": {"kernel_alignment": {"enabled": true, "max_samples": 500, "include_target": true}},
  "output": {"directory": "../outputs/seed12"}
}
```

Defaults, strict types, validation, and generated JSON Schema have one source:
`composite_krr/config/schema.py`. Unknown fields at every level, non-finite numbers, duplicate
JSON keys, invalid bounds, and inconsistent product/split settings are rejected.
Error locations identify the offending field. For a Staged Bayes configuration
with explicit overrides, use the following commands.

```bash
.venv/bin/python kite.py template --preset staged-bayes --output run.json
.venv/bin/python kite.py schema --output config.schema.json
.venv/bin/python kite.py validate run.json --no-check-paths
.venv/bin/python kite.py resolve run.json --set seed=123 --no-check-paths \
  --set split.n_train=80 --set 'output.directory="../outputs/seed123"' \
  --output configs/seed123.json
```

Once the arrays are available, run `kite.py validate configs/seed123.json`
and `kite.py run configs/seed123.json` with the project interpreter.

`resolve` expands defaults and writes a new immutable JSON file; rerunning with
identical content is allowed, replacing different content is refused. Override
values are JSON. Relative input **and output** paths resolve from the original
configuration's directory, including overrides, independently of the shell's
working directory. A resolved file uses absolute paths so moving it is safe.
For cluster portability, paths may start with `@workspace/`, `@krr/`,
`@experiments/`, or `@reports/`; `resolve --portable-workspace /path/to/ml-dev`
retains workspace tokens in the saved file. By default the workspace is the
engine repository's parent directory. `KRR_WORKSPACE_ROOT` binds those tokens
to a different runtime workspace; the experiment orchestrator sets it when
running frozen engine source. An explicit `resolved(workspace=...)` argument
takes precedence. Relative paths still resolve from the configuration file.
Configuration strings do not expand arbitrary environment variables, and
scientific settings are not inherited from the environment.

Use `@krr` for the engine in studies. The portable engine directory remains
`@workspace/Composite-KRR` for existing cluster layouts and manifests.
See [workspace setup](../../experiments/docs/workspace-layout.md#kite-checkout).

For random splits, specify exactly one of `split.n_train` (training plus CV samples) and
`split.train_fraction`. `split.n_samples` defaults to all available samples.
An explicit sample pool larger than the dataset is an error. Setting either
split field with `--set` clears the other inherited field. For predefined splits,
use only `mode: "predefined"`, `train_indices`, `validation_folds`, and
`test_indices`; validation folds may be an NPY array or NPZ with `fold0`, `fold1`,
etc. Cross-field checks also validate bounds, kernel names, and descriptor IDs.
These are global dataset indices. `train_indices` are always included in the
training portion of each inner fold; they may be an empty integer array for
ordinary K-fold CV in which every outer-training sample is validated once.
Each validation fold must leave at least one training sample. All train,
validation and held-out index groups must be disjoint.

### Target transformations

For new ml-dev studies using Yeo–Johnson, select
`yeojohnson_bounded_standard` and explicit `yeojohnson_bounds: [0.0, 2.0]`.
Preserve the original transformation and bounds for historical reproduction.

The following recipes support positive, negative, and zero targets, and apply
standardization after the named nonlinear operation:

| `target.normalization` | Nonlinear operation | Fitted nonlinear parameters |
|---|---|---|
| `signed_sqrt_standard` | `sign(y) * sqrt(abs(y))` | None; inverse `sign(z) * z**2` |
| `cbrt_standard` | `cbrt(y)` | None; inverse `z**3` |
| `signed_log_iqr_standard` | `sign(y) * log1p(abs(y) / s)` | Training IQR scale `s`; inverse `s * sign(z) * expm1(abs(z))` |
| `asinh_median_iqr_standard` | `asinh((y - m) / s)` | Training median `m` and IQR `s`; inverse `m + s * sinh(z)` |

The roots have fixed exponents; no power is fitted or searched. Scaled recipes
use linear quartiles, with zero-IQR fallback to population standard deviation,
then 1 for a constant target. Each inner training fold fits all required
quartiles/medians and the final standardizer independently. The final model
refits on its outer-training/CV pool. Centering before asinh is a distinct
nonlinear mapping from the uncentered recipe below. NumPy and CUDA cached
scoring invert every pipeline step on the original target scale, and final
metrics retain fitted offsets, scales, scale sources and standardizer state.

`target.normalization = "asinh_iqr_standard"` applies `asinh(y / s)` without
centering or a sign flip, then standardizes the transformed target. For each
target column, `s = Q75(y) - Q25(y)` uses NumPy's linear quantile interpolation.
A zero IQR falls back to the training population standard deviation, then 1
for a constant target. All parameters are fitted on each inner training fold
only and refitted on the final outer-training/CV pool; there is no parameter
search. The inverse is `s * sinh(sigma * prediction + mu)` and supports signed
targets and zero. Cached NumPy and CUDA scoring evaluate predictions in the
configured target space. Nonfinite inverse predictions remain ineligible under
the existing scoring policy; no clipping is applied.
`run_metrics.json` retains final quartiles, raw IQR, effective scale, fallback
source, quantile method, and transformed-target mean and standard deviation.

`target.normalization` accepts `boxcox_standard` (strictly positive targets)
and `yeojohnson_standard` (signed targets and zero), alongside `none`, `standard`,
`log`, `log1p`, `log_standard`, and `log1p_standard`. Both power transforms fit
one maximum-likelihood power per target column, followed by zero-mean/unit-variance
standardization. These parameters use each CV training fold only; the final
model refits them on the full outer-training/CV pool. There is no additional
CV search over powers. `run_metrics.json` retains the final fitted powers and
scaling statistics. Original-unit scoring inverts both operations.

`target.normalization = "yeojohnson_bounded_standard"` fits the Yeo–Johnson
power by marginal maximum likelihood constrained to the **closed [0, 2] interval**,
including both endpoints, then standardizes. It is a distinct opt-in recipe;
`yeojohnson_standard` retains its original unconstrained fit. The power and
standardizer are fitted independently on each inner training fold and on the
final outer-training/CV pool, without validation/test fitting or power CV search.
This constrains the likelihood optimization rather than clipping a fitted power,
predictions, labels or inverse values. For powers in [0, 2], the mathematical
Yeo–Johnson map covers the entire real line, removing the finite inverse-range
restriction possible with an unconstrained power. Numerical overflow remains
subject to the existing nonfinite-prediction policy. Native metrics retain
`lambda_bounds`, fitted powers and standardization state. NumPy and Torch cached
scoring use the same fitted transform and evaluate errors in the original units.
Historical jobs/configs keep their explicit normalization; selecting this option
requires a fresh model fit rather than replacing a trained model's inverse.

For a smooth inverse, set `target.smooth_inverse = true` alongside
`target.normalization = "yeojohnson_bounded_standard"` and
`target.yeojohnson_bounds = [0.0, 2.0]`. The default is off. Each fit records
the per-column minimum and maximum standardized training targets. For a model
output z, let b be z clipped to that interval. Invert `b + tanh(z - b)` before
restoring atom counts and elemental references. Predictions inside the interval
are unchanged. Each tail extends at most one training standard deviation.
CV uses fold-local limits and the analytic derivative `1 - tanh(z - b)^2`.
The final fit records its limits under `target_transform.smooth_inverse`.

Cached NumPy and Torch scoring support these transformations. Torch inverts them
on-device during candidate batches, matching sklearn's inverse formulas.
Nonfinite inverse predictions make a candidate ineligible; predictions are never
clipped to manufacture valid values. Final evaluation requires finite predictions. No
automatic target shift or sign change is applied.

For strictly negative physical targets, explicit `negate_log_standard` and
`negate_boxcox_standard` first multiply labels by -1, then apply the positive-only
transform and standardization. Prediction inverts every step and restores the
original negative sign before scoring. These modes require strictly negative
training labels; they do not take absolute values of mixed-sign targets.

Descriptors can apply a fixed spatial DCT after fold-fitted normalization:

```json
{"id": "angular", "path": "angular.npy", "kernel": "rbf",
 "normalization": "standard",
 "spatial_dct": {"block_size": 600, "n_components": 32}}
```

The flattened input must contain consecutive channels of `block_size` bins.
Each CV training fold fits its normalization on the original bins, applies
orthonormal DCT-II independently to each channel, and keeps modes
`0..n_components-1`. Validation and prediction reuse that fold's normalization;
the final refit uses the full outer-training pool. By default no standardization
follows the DCT. Set `spatial_dct.post_normalization` to `"standard"` to fit a
second scaler on the retained coefficients of that same training fold; validation
and prediction reuse both fitted scalers. Optional PCA follows these operations. Exact/Nyström caches,
uncached estimators and saved exact inference use the same preprocessing recipe.
With every mode retained and post-normalization `"none"`, RBF distances are
preserved relative to the same normalization without DCT. `spatial_dct` is structured-only; conversion to legacy
fields is rejected rather than dropping this operation.

Use `spatial_fft` to preserve complex Fourier coordinates after the same
fold-fitted spatial normalization:

```json
{"id": "q2", "path": "q2_sampled.npy", "kernel": "rbf",
 "normalization": "standard",
 "spatial_fft": {"block_size": 121, "n_frequencies": 17,
                 "post_normalization": "none"}}
```

Each channel uses an orthonormal real FFT and keeps frequencies starting at DC.
Coordinates are packed as DC, then sqrt(2) times the real and imaginary parts
of each interior frequency. An included even-length Nyquist mode contributes
only its unscaled real value. Thus each channel has
`min(2*n_frequencies-1, block_size)` real coordinates, all within one component
kernel. Retaining every frequency with no post-normalization preserves L2/RBF
distances of the normalized spatial bins, including validation-to-training
distances. Truncation discards high-frequency coordinates. Optional
`post_normalization: "standard"` fits another training-fold scaler and changes
that metric. Spatial normalization is always fitted before the transform, never
on the whole dataset. Choose one of `spatial_dct` and `spatial_fft`; PCA may
follow either. Both transforms use the same CV caches, final refit and saved
inference pipeline, and both require structured configuration.

`run_metrics.json` keeps `features` as the number of stored input features and
also records `kernel_features` and `transformed_feature_counts` for fitted exact
models. A fold-fitted reduction can require larger input arrays than its final
kernel representation; keep these costs separate when reporting compression.
Exact distance-cache logs also record each fold/component's preprocessing seconds,
including row gathering, fitted normalization and dimensional transforms, before
distance computation. These task durations may overlap with multiple cache workers;
their sum is not elapsed wall time. Native metrics record peak process RSS and
Torch peak allocated GPU bytes separately.

Each run records `resolved_config.json` and `resolved_config.sha256`, including
the actual random seed when `seed` was null. The output directory must be empty
unless `output.overwrite` is true; a different resolved configuration is always
refused. A `.run.lock` prevents simultaneous jobs writing the same directory.
If a process is killed, confirm it has stopped before manually removing its lock.
Use a distinct output directory for each independent job.

Completed runs also write `run_metrics.json` directly from the fitted search
object, with CV fold errors, test metrics, best parameters, timings, input and
artifact hashes, and runtime/GPU metadata. `validation_folds.npz` preserves
global training and validation indices for every CV fold. These engine artifacts
are the evidence for downstream authoritative reporting under `reports/`.
Optional [kernel alignment reports](#kernel-alignment-analysis) add training-only
CKA matrices, heatmaps, sampled row indices, and artifact checksums. Set
`reporting.kernel_alignment.include_target=true` to include per-target alignment
in the same report and run metrics, plus a target-score CSV and heatmap.

For CUDA timing studies, set `execution.torch.warmup_size` (for example 512).
The run warms distance, Gaussian-kernel, Cholesky and solve operations in its
own process and configured precision, synchronizes, then starts the training
timer. Deterministic inputs preserve random state. `run_metrics.json` records
warm-up separately. Total elapsed time includes warm-up, which defaults to zero.

`training_stage_seconds` records wall-clock durations for input and estimator
preparation, bandwidth prior estimation, cache preparation, the search stages,
and the work between search and evaluation. When applicable it records distance
cache reference release, Python garbage collection, PyTorch CUDA allocator
trimming, the final model refit, and search journal finalization separately.
The timings follow the existing execution boundaries and can include time
spent waiting for the device. `training_unattributed_seconds` is the training
total minus the recorded stages, including work between timers.

`phase_profile` records process CPU seconds and wall-clock offsets for the main
run phases. Add `start_offset_seconds` to `started_unix_seconds` to align a phase
with external GPU samples. Process CPU time counts all threads in the fit
process and may exceed wall time. It excludes time waiting for I/O or CUDA and
CPU time consumed by separate worker processes.

TOML remains supported, including legacy `[krr]` wrappers. Existing flat uppercase
JSON/TOML fields remain readable and can be migrated:

```bash
.venv/bin/python krr_cli.py migrate legacy.toml --output migrated.json
```

Legacy product indices are translated into descriptor names. Legacy `N_TRAIN`
and `TRAIN_VAL_SPLIT` must agree when both are supplied; an inconsistent pair is
an error. New configurations should use the structured schema. To run a configuration from Python without changing global settings, use

```python
from composite_krr.config import KRRConfig, run

execution = run(KRRConfig.load(path))
```

## Sweeps and HPC jobs

`composite_krr.estimators.saved_model.SavedExactModel` evaluates saved exact-KRR dual coefficients without
new fitting or hyperparameter search. It rebuilds descriptor and target transforms
using the original training rows only. Callers must verify input/artifact hashes
and reproduce the original saved held-out predictions before external evaluation.
Scalar targets with no PCA or linear baseline are supported, including kernel
products, on NumPy or PyTorch. This inference API does not start a new training run;
new training runs still use `main.py --config` below.

Each Slurm job can invoke `main.py --config /path/to/its-run.json`. Keep scientific
settings in these files and scheduler resources in the sibling `experiments/`
repository. That repository owns study matrices, immutable expanded plans,
Newton/Stokes profiles, Slurm rendering, preflight, and submission. It validates
and freezes each KRR config before submission. Cluster submission still requires
a fresh matching preflight and explicit confirmation.

Within the `ml-dev` workspace, follow the root [AGENTS.md](../../AGENTS.md), the
[experiment lifecycle](../../experiments/docs/reference.md#study-lifecycle), and the target
cluster's [Newton](../../docs/NEWTON.md) or [Stokes](../../docs/STOKES.md) guide.
`main.py --config` is the scientific command used inside a planned job; it does
not replace the workspace's required planning and submission procedure. Set
the compute backend and worker counts explicitly in the JSON: requesting a GPU
or CPUs in Slurm does not change `execution.backend`, `execution.n_jobs`, or
`execution.distance_cache.n_jobs`.

For a sweep, define the matrix and per-run overrides in
[experiments](../../experiments/docs/reference.md#packed-jobs-arrays-and-krr-sweeps).
Use a distinct output directory for each run. Finalize completed studies
through the [reporting workflow](../../reports/README.md#source-of-truth).

## Inference export

The default research record includes predictions and fit parameters. For
reuse with new samples, enable `reporting.save_model` before fitting. The
engine writes and hashes `model.pkl` before publishing `run_metrics.json`.
It contains the fitted estimator, including its fitted transformations,
the resolved configuration and target names. For a compact run, use
[the extraction command](../../reports/README.md#run-records).

Load only a trusted, verified file, in the matching Python, package and
backend environment. Pickle can execute code. Loaders for catalog generation
and plots never unpickle models. Supply the same sample-by-descriptor object
matrix as at training, including the same descriptor ordering and widths.
Descriptor banks and descriptor generation remain separate inputs.

```python
import pickle
from pathlib import Path

bundle = pickle.loads(Path("model.pkl").read_bytes())
predictions = bundle["estimator"].predict(X)
```

Keep the exact environment and required accelerator available. Historical
runs without this opt-in file cannot be assumed to contain a complete estimator.
