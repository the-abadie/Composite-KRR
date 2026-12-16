# Search controls and trial evidence

Configured runs record search evidence automatically. Reproduce an older
run from its saved config and engine revision. The journal records what
happened during one fit. Each new fit starts independently.

## G4 and H20 journals

For [G4 searches](reference.md#g4-convergence-searches), read
`search_history.jsonl` alongside the resolved config and `search_summary.json`.
For live Newton work, [peek](../../experiments/docs/reference.md#monitor-newton-studies-with-peek)
summarizes these events. A partial journal can end before refitting or scoring.

| Evidence | Interpretation |
|---|---|
| `kernel_block_selection` | G3 and G4 record active and excluded zero-based descriptor indices and excluded IDs before estimating bandwidths. The same fields appear under `settings.kernel_block_selection` in the summary. |
| `trial`, `g4_rejected` | A scored trial has parameters and fold scores. A failed factorization or nonfinite evaluation consumes a slot and records its reason without a scored trial. |
| `g3_screen`, `g4_check` | A fresh screen reports additions and pruning. A check can reuse a screen when the incumbent is unchanged. |
| `g4_admission`, `g4_expansion_step` | Admission probes are additional objective calls. Adam expansion probes use the local allowance. An accepted fraction refers to that expansion event only. |
| `g4_gradient`, `g4_local_end` | Gradient work and a local solver stopping reason. Other starts or cycles may follow. |
| `g4_slsqp_end` | One SLSQP invocation, including budget exits. Cycle zero denotes initial refinement. |
| `g4_scaling` | R1b records the number of Adam gradient samples and the diagonal coordinate scales at handoff. |
| `g4_recovery` | R2 records the trigger, projected residual, probe count, accepted fraction and best local MAE. A null fraction means no restart. |
| `g4_beam_start`, `g4_beam_branch`, `g4_beam_end` | R3 records the leader and challenger, each branch's starting CV MAE and the winner. The same cycle number can contain two screens. `g4_beam_duplicate` skips a repeated start and `g4_beam_fallback` records identical initial mixtures. |
| `g4_cycle_end`, `g4_end` | The cycle gain is a fractional reduction in best exact CV MAE. Only `converged` certifies the configured local checks. `cycle_limit` and `duplicate_stall` are separate stops. |

In [G4's counters](../composite_krr/search/kite/trials.py), `objective_evaluations` adds recorded trials,
fresh screens, rejected evaluations and admission probes. Gradient calls have
their own counter. Read the last complete event on the relevant timer.
A job's elapsed time also includes startup, distance caching, refit and reporting.

A rejected admission attempt emits `g4_probe_rejected` and counts once
under admission probes. If the incumbent cannot supply a finite expansion
gradient, `invalid_screen` ends expansion and preserves its exact CV score.
Extreme adjoints may require an early contraction to check finiteness before
recording a trial. A later Jacobian request reuses that result. Time-budgeted
G1 through G3 runs record invalid trials as `g1_rejected` and skip them when
choosing starts. A failed G3 screen emits `g3_screen_rejected`.

The `low_gain` stop uses the fractional CV MAE reductions in `g4_cycle_end`
and records them in `g4_end.gains`. By default it skips the next screen, so the last
`g4_check` describes the incumbent entering the last completed cycle.
Set `search.g4_budget.final_diagnostic_screen` to `true` for a check after
the last completed cycle at a low-gain stop or the budget ceiling. A passing
check records `converged`. Earlier engine revisions automatically checked
at the budget ceiling.

The bandwidth priors and initial search bounds follow `active_blocks` order.
Trial and selected `kernel_blocks`, screen directions, admission probes and
restart block indices always reference the original configuration.

### Screening diagnostics

For a configured G4 run, enable the trace with
`kite.py run run.json --set reporting.screening_diagnostics=true`.
To request a separate final check, add
`--set search.g4_budget.final_diagnostic_screen=true` in a fresh output
directory. Both flags default to false. Neither changes the trial budget.

Every completed fresh screen produces a `g4_screen_cost` event. Use
`screen_id` to join it to `g4_check`. A rejected screen produces
`g4_rejected` without a completed cost or stationarity check.
The two R3 branches have independent costs before
the first global check. Group by cycle and branch, and keep events with
`diagnostic=true` separate when comparing routine work.

| Field | Unit and scope |
|---|---|
| `seconds` | Wall time around expansion including incumbent solve, ranking, probes, admission and screen journaling. CUDA synchronizes at both boundaries. This overlaps the optional `screen_inclusive` profile. |
| `fold_builds`, `builds` | One build produces training and validation distances for one block, metric and fold. Groups give original block index, metric, fold count and purpose (`stage`, `admit`, `restore`, `probe` or `retry`). Admission can rebuild a staged geometry. Initial cache construction precedes screening. |
| `cache_hits` | One hit per block and metric group ranked from the base or extra cache, even when several profiles share it. With [screening reuse](reference.md#reusing-staged-g4-distances), `staged` counts groups ranked from retained matrices and `promotion` counts avoided admission, probe and restoration builds. Absent counts are zero. |
| `host_to_device_bytes`, `device_to_host_bytes` | Distance payloads crossing the host boundary, including temporary staging, repeated streams and residency changes. Same-device operations count zero. Excludes features, model vectors, scalar results and allocator overhead. |
| `before`, `after` | Stored base and extra geometry counts and distance bytes on host and device. Counts packed storage once per geometry and excludes temporary workspaces. `staged_host_bytes` reports retained staging separately, as CPU tensors can also be live. Use `g3_screen.distances.peak_bytes` for the within-screen maximum. |

Each `g4_check` names the screened incumbent trial and the latest SLSQP
call, including its branch, status and endpoint residual. The solver may
have returned a different point or worked on another branch. Inspect
`projected_ok`, `slope_ok` and `gains_ok` separately. A reused check
references the original screen and charges zero `screen_seconds` and
`screen_evaluations`. A fresh final screen costs one objective and one
gradient, with `trigger` recording the stop that requested it. An earlier
duplicate stall or convergence can end the search without that screen.

Read `g4_end.stopping` or `search_summary.json` → `settings.stopping`.
If the winning trial changed after `last_check`, including during FP64
finishing, `checked` is false and stationarity is `unchecked`. Otherwise
`failed` identifies a violated gradient or slope tolerance, `incomplete`
means a missing slope with an acceptable gradient, and `passed` means both
local tests passed. Only the existing `converged` reason also certifies the
gain test. Solver success alone certifies none of these conditions.

### SLSQP termination

In `search_summary.json`, `settings.slsqp` counts calls and successes. Inspect
`success_no_step_high_residual` for successful exits that tried no other feasible
point and still exceeded the projected-gradient tolerance from `g4_start`.
This flag is diagnostic only. It does not change the solver or trigger retries.

Each `g4_slsqp_end` records SciPy status, iterations, fresh evaluations and
gradients, exact starting MAE and the best local MAE including warm-up.
The starting point may be cached or recomputed. `tried_new_point` distinguishes
probing another feasible point from staying at the start. `step_inf` measures
the largest absolute coordinate change between start and return. The projected
residuals use the scaled smooth objective. A missing or rejected derivative
at the returned point gives a null residual, counted separately on success.
No extra CV solves or gradient calls are made to fill missing values.

## Staged random and Bayesian search

The default staged budget is 200/200/50 random trials and four recentered
50-trial Bayesian rounds. The 650-trial ceiling applies to the standard
single-target search. Explicit configuration and early stopping affect the
actual count.

With `model.mtl_mode="coupled"`, the kernel search is followed by a
`Task coupling` stage. Its trial records contain the fixed input-kernel
parameters, the tested `task_coupling`, and the per-fold scores. Its grid adds
one evaluation per strength to the configured kernel search budget. See
[multi-target learning](reference.md#multi-target-learning).

## Configuration

The template, JSON schema and bundled `config.json` expose the search controls.
Coupled runs record the mode and grid in `resolved_config.json`. Shared-kernel
runs omit the default MTL fields from canonical JSON to preserve historical
configuration digests. The example below shows the search defaults.

```json
"search": {
  "seed": null,
  "history_batch_size": 32,
  "task_couplings": [0, 0.25, 0.5, 0.75, 1],
  "alpha_bounds": [1e-9, 100.0],
  "gamma_bounds": [1e-9, 100.0],
  "gamma_prior_max_samples": 5000,
  "gamma_prior_decades": 2.5,
  "refine_decades": 1.0,
  "top_k_fraction": 0.25,
  "top_k_min_candidates": 5,
  "top_k_padding_decades": 0.5,
  "stage3_weight_concentration": 25.0,
  "random": {"stage1": 200, "stage2": 200, "stage3": 50},
  "bayesian": {
    "trials": 200,
    "rounds": 4,
    "recenter": true,
    "reuse_observations": true,
    "timeout": null,
    "patience": 75,
    "batch_size": 1,
    "refine_decades": 0.6,
    "weight_logit_radius": 3.0,
    "min_delta_absolute": 0.0,
    "min_delta_relative": 0.0,
    "sampler": {
      "multivariate": true,
      "group": false,
      "n_startup_trials": 10,
      "n_ei_candidates": 24,
      "constant_liar": false,
      "consider_endpoints": false,
      "consider_magic_clip": true,
      "prior_weight": 1.0
    }
  },
  "scoring": "neg_mean_absolute_error",
  "target_space": "original"
}
```

`seed` at the top level continues to control data splitting, folds and model
randomness. `search.seed` controls optimizer proposals and prior subsampling;
null inherits the top-level seed. The effective optimizer seed is saved directly
in `run_metrics.json` and `search_summary.json`, even when the declared value is
null. Changing only `search.seed` leaves ordered outer/CV indices unchanged.

| Control | Meaning |
|---|---|
| `gamma_prior_decades` | Initial gamma range is the median-based center divided/multiplied by `10**value`, clipped to legal bounds. |
| `refine_decades` | Stage 2 range around the Stage 1 winner, using the same decade convention. |
| `top_k_padding_decades` | Padding around Stage 3 top-candidate log ranges. |
| `stage3_weight_concentration` | Dirichlet concentration around the top candidates' mean weights. |
| `bayesian.refine_decades` | Bayesian alpha/gamma range around this run's best random candidate. |
| `bayesian.rounds` | Divide the total Bayesian trial cap into successive local searches, recentering on the best candidate from this same run. Default 4; set 1 for a single local search. |
| `bayesian.recenter` | True moves each new round's box to the incumbent. False keeps the original numeric alpha/gamma/logit box while restarting the sampler and enqueuing the current incumbent. Default true. |
| `bayesian.reuse_observations` | Let TPE learn from eligible completed CV observations in earlier stages/rounds of this same run, without counting them as new evaluations. Default true. |
| `bayesian.weight_logit_radius` | Natural-logit radius around the Bayesian weight center. |
| `bayesian.min_delta_absolute` | Absolute score improvement required to reset meaningful-progress patience. |
| `bayesian.min_delta_relative` | Relative improvement threshold, multiplied by the absolute anchor score. |
| `bayesian.sampler` | Explicit Optuna TPE options; grouping requires `multivariate=true`. |
| `history_batch_size` | Maximum cached candidate count between history checkpoints, rounded up to a whole GPU candidate batch. |

The meaningful improvement threshold is
`max(min_delta_absolute, min_delta_relative * abs(anchor_score))`. Improvement is
strictly greater than this threshold. Small gains accumulate against the last
meaningful anchor. The exact best-scoring model is always retained, even when its
gain is too small to reset patience. Zero tolerances preserve the previous
stopping rule. A batched Bayesian search finishes the already evaluated batch
before stopping.

When `bayesian.rounds > 1`, the total `trials` budget is divided as evenly as
possible (earlier rounds receive any remainder). Each round has a fresh TPE
study, with a deterministic seed derived from `search.seed` after round 1, and
reevaluates its current center as its first counted trial. No observations or
fitted parameters are imported from other runs. Alpha and gamma boxes are
recentered within the original legal bounds; weight-logit boxes are recentered
on the same incumbent. All earlier candidates remain eligible for final model
selection. Patience resets per round; unused patience-stopped trial allocations
are not transferred. `timeout` covers the entire Bayesian phase. Bounds, counts,
stop reasons and scores are recorded per round, and aggregate history keeps
sequential evaluation indices. A single round retains the original proposal
sequence, seed, bounds, history naming and stopping behavior.

For a fixed-box restart control, set `rounds > 1` and `recenter=false`. This
retains the same derived sampler seeds and new-evaluation budget as moving
rounds. All boxes stay equal to the first round's actual numeric box, while the
current best is still enqueued and all earlier candidates remain eligible.

With `reuse_observations=true`, the engine imports completed observations only
from the current run's in-memory random-stage and prior-round results. It never
loads a model or history from another run. Only finite, positive-parameter
candidates representable inside the current static alpha/gamma/logit box are
eligible. Excluded counts distinguish invalid scores/parameters, exact zero
weights that finite logits cannot represent, and points outside the box.
Softmax's common-offset invariance allows an equivalent logit
vector to fit the box without changing the observed weights. Imported trials
retain their exact original canonical parameters and fold scores; they are not
rescored or counted toward the new-trial budget. The usual counted first center
evaluation remains in place. TPE startup sees the eligible observed data, while
patience, cap, progress and plotting count only new evaluations.

`observations_imported` JSONL events retain each eligible source stage/trial,
canonical and sampler parameters, fold scores and exclusions. These events do
not increment `n_trials`. Per-round bounds record the actual `sampler_seed`,
reuse flag and import/exclusion counts. The normal trial history contains each
computed candidate once, and all computed candidates remain eligible for final
selection. A new run still starts from scratch even when this option is enabled.

For example, CLI overrides can vary optimizer randomness and refinement width:

```bash
.venv/bin/python krr_cli.py resolve run.json \
  --set search.seed=123 \
  --set search.gamma_prior_decades=3.0 \
  --set search.bayesian.refine_decades=0.6 \
  --set search.bayesian.min_delta_relative=0.001 \
  --output configs/search-seed123.json
```

Structured TOML uses `[search]`, `[search.bayesian]` and
`[search.bayesian.sampler]`. Legacy flat conversion supports explicit aliases
including `KRR_SEARCH_SEED`, `KRR_GAMMA_PRIOR_DECADES`, `KRR_REFINE_DECADES`,
`KRR_TOP_K_PADDING_DECADES`, `KRR_STAGE3_WEIGHT_CONCENTRATION`,
`KRR_BAYESIAN_REFINE_DECADES`, `KRR_BAYESIAN_WEIGHT_LOGIT_RADIUS`,
`KRR_BAYESIAN_MIN_DELTA_ABSOLUTE`, `KRR_BAYESIAN_MIN_DELTA_RELATIVE`,
`KRR_BAYESIAN_SAMPLER` and `KRR_HISTORY_BATCH_SIZE`.

## Saved artifacts

| File | Contents |
|---|---|
| `resolved_config.json` | Declared and defaulted configuration, including every exposed search setting. |
| `search_history.jsonl` | Append-only events: settings, numerical gamma centers, stage bounds/distributions, every recorded candidate and fold scores, failures, stage completion and final status. |
| `search_summary.json` | Effective settings, seed context, per-stage counts/bounds/times/stop reasons, selected parameters, best-so-far evidence and the history SHA-256. |
| `run_metrics.json` | Explicit search configuration and effective optimizer seed, plus hashes of completed search artifacts. |

A trial event stores canonical `alpha`, `gammas` and normalized `kernel_weights`,
including fixed Stage 1 weights. It also retains sampled parameter names or TPE
logits, ordered `split_scores`, mean/std score, failed-fold indices, validity,
best-so-far, elapsed search wall time and timing. Scores retain sklearn's maximize convention; negative
MAE remains negative. Non-finite values are JSON null, accompanied by failure
status rather than nonstandard NaN/Infinity tokens. Actual adaptive bounds and
Dirichlet parameters are saved numerically, not reconstructed from rounded logs.

Cached random candidates are sampled before scoring and flushed after each
completed checkpoint batch. GPU checkpoint boundaries align with the configured
candidate batch size. The history records measured batch wall time and an
explicitly labeled amortized time per candidate. It does not claim an individual
wall time for parallel solves. Uncached sklearn random search flushes at stage
completion; individual sequential Bayesian evaluations and completed Bayesian
batches flush immediately. An interrupted in-flight batch has no completed fold
scores. Caught batch exceptions retain its proposed parameters with failed status.
Already flushed records survive later preparation/scoring/refit failures, with a
failed summary for caught exceptions. A hard process kill can leave only the
complete JSONL lines written before the kill and no final summary. File close
flushes writes to the filesystem; there is no per-trial fsync or guarantee against
host/filesystem power loss. Existing evidence files are never replaced or resumed.

Optional kernel-contribution searches use distinct
`kernel_contribution_searches/single_<index>` and `drop_<index>` directories with
the same artifacts. Their hashes are included in the main native metrics.

Direct Python callers can pass `search_output_dir` and optional `search_context`
to `staged_random_search_cv`. Without an output directory the API performs no
evidence-file writes. Candidate proposal settings and selection behavior are the
same with or without recording.
