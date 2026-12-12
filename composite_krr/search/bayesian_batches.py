"""Batch and score candidates, with patience and progress accounting."""
import logging
from time import monotonic, perf_counter

import numpy as np
from sklearn.model_selection import cross_val_score

from composite_krr.cv.scoring import (
    resolve_candidate_hyperparameter_arrays,
    score_candidates_from_cache,
)
from composite_krr.search.cache import _cache_distance_dtype
from composite_krr.search.parameters import _clone_with_params

logger = logging.getLogger("search")

from composite_krr.search.bayesian_trials import (
    _prefix_params,
    _suggest_bayesian_params,
)


def _optimize_bayesian_search_batched(
    study,
    estimator,
    X,
    y,
    *,
    n_components: int,
    n_terms: int,
    alpha_bounds: tuple[float, float],
    gamma_bounds: list[tuple[float, float]],
    kernel_weight_bounds: tuple[float, float],
    kernel_weight_center,
    kernel_weight_logit_radius: float,
    scoring: str,
    cv,
    n_jobs,
    blas_threads: int | None,
    timeout: float | None,
    patience: int | None,
    n_trials: int,
    prefix: str,
    stage_name: str,
    distance_cache,
    cached_scoring_backend: str,
    pytorch_device: str | None,
    pytorch_devices,
    pytorch_candidate_batch_size: int,
    bayesian_batch_size: int,
    milestones: set[int],
    trial_callback=None,
    failure_callback=None,
    progress=None,
    trial_offset=0,
) -> None:
    start_time = monotonic()
    completed_trials = 0

    while completed_trials < n_trials:
        if timeout is not None and monotonic() - start_time >= timeout:
            logger.warning(
                f"{stage_name} stopped after reaching timeout "
                f"({timeout:.1f} seconds)."
            )
            return

        batch_size = min(bayesian_batch_size, n_trials - completed_trials)
        trials = []
        params_batch = []
        for _ in range(batch_size):
            trial = study.ask()
            params = _suggest_bayesian_params(
                trial,
                n_components=n_components,
                n_terms=n_terms,
                alpha_bounds=alpha_bounds,
                gamma_bounds=gamma_bounds,
                kernel_weight_bounds=kernel_weight_bounds,
                kernel_weight_center=kernel_weight_center,
                kernel_weight_logit_radius=kernel_weight_logit_radius,
            )
            trials.append(trial)
            params_batch.append(params)

        scoring_started = perf_counter()
        try:
            split_scores = _score_bayesian_param_batch(
                estimator,
                X,
                y,
                params_batch,
                scoring=scoring,
                cv=cv,
                n_jobs=n_jobs,
                blas_threads=blas_threads,
                prefix=prefix,
                distance_cache=distance_cache,
                cached_scoring_backend=cached_scoring_backend,
                pytorch_device=pytorch_device,
                pytorch_devices=pytorch_devices,
                pytorch_candidate_batch_size=pytorch_candidate_batch_size,
            )
        except Exception as exc:
            if failure_callback is not None:
                for trial in trials:
                    failure_callback(trial, exc, {"scope": "failed_batch", "batch_size": len(trials),
                                                  "batch_wall_seconds": perf_counter() - scoring_started})
            raise
        batch_seconds = perf_counter() - scoring_started
        mean_scores = _mean_finite_scores(split_scores)

        stop_requested = False
        for trial, mean_score, trial_split_scores in zip(
            trials,
            mean_scores,
            split_scores,
        ):
            value = float(mean_score) if np.isfinite(mean_score) else -np.inf
            trial.set_user_attr("split_scores", trial_split_scores.tolist())
            trial.set_user_attr("timing", {"scope": "bayesian_batch", "batch_wall_seconds": batch_seconds,
                                           "batch_size": len(trials), "amortized_seconds": batch_seconds / len(trials)})

            completed_trial = study.tell(trial, value)
            if trial_callback is not None:
                trial_callback(study, completed_trial)
            completed_trials += 1
            _log_batched_progress(
                stage_name,
                completed_trials,
                n_trials,
                milestones,
            )
            if not stop_requested:
                stop_requested = _batched_patience_stop_requested(
                    study, completed_trial,
                    patience=patience,
                    stage_name=stage_name,
                    progress=progress,
                    trial_offset=trial_offset,
                )

        if stop_requested:
            return


def _score_bayesian_param_batch(
    estimator,
    X,
    y,
    params_batch: list[dict],
    *,
    scoring: str,
    cv,
    n_jobs,
    blas_threads: int | None,
    prefix: str,
    distance_cache,
    cached_scoring_backend: str,
    pytorch_device: str | None,
    pytorch_devices,
    pytorch_candidate_batch_size: int,
) -> np.ndarray:
    if distance_cache is None:
        return np.asarray(
            [
                cross_val_score(
                    _clone_with_params(estimator, prefix=prefix, **params),
                    X,
                    y,
                    scoring=scoring,
                    cv=cv,
                    n_jobs=n_jobs,
                    error_score="raise",
                )
                for params in params_batch
            ],
            dtype=float,
        )

    prefixed_params = [_prefix_params(params, prefix) for params in params_batch]
    alphas, gammas, weights = resolve_candidate_hyperparameter_arrays(
        estimator,
        prefixed_params,
        distance_cache,
    )
    return score_candidates_from_cache(
        alphas=alphas,
        gammas=gammas,
        weights=weights,
        cache=distance_cache,
        scoring=scoring,
        backend=cached_scoring_backend,
        n_jobs=n_jobs,
        blas_threads=blas_threads,
        pytorch_device=pytorch_device,
        pytorch_devices=pytorch_devices,
        pytorch_dtype=_cache_distance_dtype(distance_cache),
        pytorch_candidate_batch_size=pytorch_candidate_batch_size,
    )


def _mean_finite_scores(split_scores: np.ndarray) -> np.ndarray:
    split_scores = np.asarray(split_scores, dtype=float)
    mean_scores = np.full(split_scores.shape[0], -np.inf, dtype=float)
    valid_rows = np.all(np.isfinite(split_scores), axis=1)
    if np.any(valid_rows):
        mean_scores[valid_rows] = np.mean(split_scores[valid_rows], axis=1)
    return mean_scores


def _log_batched_progress(
    stage_name: str,
    completed_trials: int,
    n_trials: int,
    milestones: set[int],
) -> None:
    if completed_trials in milestones:
        logger.info(
            f"{stage_name} progress: "
            f"{completed_trials}/{n_trials} ({completed_trials / n_trials:.0%})"
        )


def _batched_patience_stop_requested(
    study,
    latest_trial,
    *,
    patience: int | None,
    stage_name: str,
    progress=None,
    trial_offset=0,
) -> bool:
    if patience is None:
        return False

    last_improvement = study.best_trial.number if progress is None else progress.last_trial
    trials_since_improvement = latest_trial.number - last_improvement
    if trials_since_improvement < patience:
        return False

    logger.warning(
        f"{stage_name} stopped after {trials_since_improvement} "
        "trials without improvement "
        f"(last meaningful improvement trial {last_improvement + 1 - trial_offset})."
    )
    return True
