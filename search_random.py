from dataclasses import dataclass, replace
from contextlib import nullcontext
from search_evidence import SearchJournal, describe_distribution
import gc
from time import perf_counter

import numpy as np
import logging
from composite_krr.reporting.logging_utils import time_dif
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV
from sklearn.utils import check_random_state

from composite_krr.kernels.bandwidth import (
    estimate_gamma_bounds,
    _gamma_centers_from_distance_cache,
    _gamma_centers_from_full_data,
    _gamma_center_from_distance_medians,
    _positive_finite_median,
    _positive_finite_median_torch,
    _is_torch_tensor,
    _narrow_log_bounds_around,
    _as_component_bounds,
    _looks_like_single_bounds,
    _validate_log_bounds,
    _geometric_midpoint,
)
from composite_krr.kernels.mixing import kernel_term_count
from composite_krr.estimators import CompositeKRREstimator as CompositeKRREstimator  # Historical import path
from composite_krr.cv.scoring import (
    cache_with_task_coupling,
    candidate_task_coupling,
    normalize_cached_scoring_backend,
    resolve_candidate_hyperparameter_arrays,
    score_candidates_from_cache,
)
from composite_krr.estimators.inputs import resolve_kernel_hyperparameters, resolve_sequence
from composite_krr.cv.cache import build_distance_cache
from composite_krr.cv.targets import extract_regressor, extract_target_transformer
from composite_krr.cv.nystrom_cache import build_nystrom_distance_cache
from composite_krr.cv.nystrom_torch import nystrom_cache_to_pytorch
from composite_krr.cv.nystrom_folds import is_nystrom_distance_cache, is_nystrom_regressor
from composite_krr.kernels.functions import UnsupportedDistanceKernelError
from composite_krr.reporting.history import (
    attach_random_search_history,
    combined_random_search_history,
    log_random_search_improvements,
    offset_bayesian_search_history,
)
from search_bayes import BayesianSearchResult, fit_bayesian_search

logger = logging.getLogger("search")

time_log = logging.getLogger("timing")

class LogUniformListBounds:
    def __init__(self, bounds: list[tuple[float, float]]):
        if not bounds:
            raise ValueError("bounds must contain at least one component.")
        for low, high in bounds:
            if low <= 0 or high <= low:
                raise ValueError(
                    "Expected 0 < low < high for log-uniform bounds, "
                    f"got {(low, high)}."
                )

        self.bounds = [(float(low), float(high)) for low, high in bounds]

    def rvs(self, random_state=None):
        rng = check_random_state(random_state)
        return [
            float(loguniform(low, high).rvs(random_state=rng))
            for low, high in self.bounds
        ]


class SimplexWeightDistribution:
    def __init__(
        self,
        size: int,
        *,
        center: list[float] | np.ndarray | None = None,
        concentration: float | None = None,
        min_alpha: float = 1e-3,
    ):
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}.")

        self.size = size
        if center is None:
            alpha = np.ones(size, dtype=float)
        else:
            center = _normalize_weights(center, size=size)
            if concentration is None or concentration <= 0:
                raise ValueError(
                    "concentration must be positive when center is provided."
                )
            alpha = center * float(concentration)

        self.alpha = np.maximum(alpha, min_alpha)

    def rvs(self, random_state=None):
        rng = check_random_state(random_state)
        return rng.dirichlet(self.alpha).tolist()


class CachedRandomSearchCV:
    def __init__(
        self,
        *,
        estimator,
        param_distributions: dict,
        n_iter: int,
        scoring,
        cv,
        random_state=None,
        n_jobs=None,
        blas_threads: int | None = 1,
        refit=True,
        distance_cache,
        cached_scoring_backend: str = "numpy",
        pytorch_device: str | None = "auto",
        pytorch_devices=None,
        pytorch_candidate_batch_size: int = 1,
        stage_recorder=None,
        allow_no_winner=False,
    ):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.scoring = scoring
        self.cv = cv
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.blas_threads = blas_threads
        self.refit = refit
        self.distance_cache = distance_cache
        self.cached_scoring_backend = cached_scoring_backend
        self.pytorch_device = pytorch_device
        self.pytorch_devices = pytorch_devices
        self.pytorch_candidate_batch_size = pytorch_candidate_batch_size
        self.stage_recorder = stage_recorder
        self.allow_no_winner = allow_no_winner

    def fit(self, X, y):
        candidates = list(
            ParameterSampler(
                self.param_distributions,
                n_iter=self.n_iter,
                random_state=self.random_state,
            )
        )
        if not candidates:
            raise ValueError("ParameterSampler produced no candidates.")

        batch_size = len(candidates)
        if self.stage_recorder is not None:
            requested = self.stage_recorder.parent.settings["history_batch_size"]
            execution_batch = self.pytorch_candidate_batch_size if normalize_cached_scoring_backend(self.cached_scoring_backend) == "pytorch" else 1
            batch_size = max(execution_batch, ((requested + execution_batch - 1) // execution_batch) * execution_batch)
        scored_batches = []
        for start in range(0, len(candidates), batch_size):
            stop = min(len(candidates), start + batch_size)
            scoring_started = perf_counter()
            try:
                scores = self._score_batch(candidates[start:stop])
            except Exception as exc:
                if self.stage_recorder is not None:
                    self.stage_recorder.failed_batch(candidates[start:stop], exc,
                                                     seconds=perf_counter() - scoring_started)
                raise
            scores = np.asarray(scores, dtype=float)
            if self.stage_recorder is not None:
                self.stage_recorder.random_batch(candidates[start:stop], scores,
                                                 seconds=perf_counter() - scoring_started)
            scored_batches.append(scores)
        split_scores = np.concatenate(scored_batches, axis=0)
        failed_fold_mask = ~np.isfinite(split_scores)
        valid_candidates = ~np.any(failed_fold_mask, axis=1)
        mean_scores = np.full(len(candidates), -np.inf, dtype=float)
        std_scores = np.full(len(candidates), np.nan, dtype=float)
        if np.any(valid_candidates):
            mean_scores[valid_candidates] = np.mean(
                split_scores[valid_candidates],
                axis=1,
            )
            std_scores[valid_candidates] = np.std(
                split_scores[valid_candidates],
                axis=1,
            )
        elif not self.allow_no_winner:
            raise ValueError(
                "All cached random-search candidates failed during CV scoring. "
                "Try increasing `KRR_ALPHA_BOUNDS`, using `KRR_COMPUTE_DTYPE = "
                "\"float64\"`, or disabling the distance cache."
            )
        best_index = int(np.argmax(mean_scores))

        ranks = np.empty(len(mean_scores), dtype=int)
        ranks[np.argsort(-mean_scores)] = np.arange(1, len(mean_scores) + 1)

        self.cv_results_ = {
            "params": candidates,
            "mean_test_score": mean_scores,
            "std_test_score": std_scores,
            "rank_test_score": ranks,
        }
        for split_id in range(split_scores.shape[1]):
            self.cv_results_[f"split{split_id}_test_score"] = split_scores[:, split_id]

        self.best_index_ = best_index
        self.best_params_ = candidates[best_index]
        self.best_score_ = float(mean_scores[best_index])
        self.n_splits_ = split_scores.shape[1]
        self.failed_fold_scores_ = int(np.count_nonzero(failed_fold_mask))
        self.failed_candidates_ = int(np.count_nonzero(~valid_candidates))
        self.n_jobs_ = self.n_jobs
        self.blas_threads_ = self.blas_threads
        scoring_backend = normalize_cached_scoring_backend(self.cached_scoring_backend)
        self.cached_scoring_backend_ = scoring_backend
        self.parallel_backend_ = (
            "pytorch"
            if scoring_backend == "pytorch"
            else "serial" if self.n_jobs in (None, 1) else "threading"
        )
        self.parallel_granularity_ = (
            "candidate_batch"
            if scoring_backend == "pytorch"
            else "candidate" if self.n_jobs in (None, 1) else "candidate_fold"
        )
        if self.failed_fold_scores_ > 0:
            logger.warning(
                "%s cached fold score(s) failed due to singular or invalid "
                "kernel systems; %s candidate(s) were excluded from selection.",
                self.failed_fold_scores_,
                self.failed_candidates_,
            )

        if self.refit:
            self.best_estimator_ = clone(self.estimator)
            self.best_estimator_.set_params(**self.best_params_)
            self.best_estimator_.fit(X, y)

        return self

    def _score_batch(self, candidates):
        # Coupling changes fold-local output kernels, never the input distances.
        groups = {}
        for i, params in enumerate(candidates):
            strength = candidate_task_coupling(self.estimator, params)
            groups.setdefault(strength, []).append(i)
        scores = np.empty((len(candidates), len(self.distance_cache.folds)))
        for strength, indices in groups.items():
            cache = cache_with_task_coupling(self.distance_cache, strength)
            alphas, gammas, weights = resolve_candidate_hyperparameter_arrays(
                self.estimator, [candidates[i] for i in indices], cache)
            scores[indices] = score_candidates_from_cache(
                alphas=alphas, gammas=gammas, weights=weights, cache=cache,
                scoring=self.scoring, backend=self.cached_scoring_backend,
                n_jobs=self.n_jobs, blas_threads=self.blas_threads,
                pytorch_device=self.pytorch_device, pytorch_devices=self.pytorch_devices,
                pytorch_dtype=_cache_distance_dtype(cache),
                pytorch_candidate_batch_size=self.pytorch_candidate_batch_size,
            )
        return scores


@dataclass(frozen=True)
class StagedRandomSearchResult:
    stage1: object
    stage2: object
    stage3: object | None
    final_params: dict
    timings: list[tuple[float, float, str]]
    bayesian_stage: BayesianSearchResult | None = None
    final_estimator_: object | None = None
    search_evidence_: dict | None = None
    coupling_stage: object | None = None
    family_stages: tuple = ()
    extra_local_stages: tuple = ()
    ordered_stages: tuple = ()

    @property
    def stages(self) -> tuple[object, ...]:
        return tuple(
            stage
            for stage in (self.stage1, self.stage2, *self.extra_local_stages, self.stage3, *self.family_stages)
            if stage is not None
        )

    @property
    def final_stage(self):
        if self.ordered_stages:
            return _best_search_stage([*self.ordered_stages, *([self.coupling_stage] if self.coupling_stage else [])])
        return _best_search_stage(
            [
                stage
                for stage in (*self.stages, self.bayesian_stage, self.coupling_stage)
                if stage is not None
            ]
        )

    @property
    def best_estimator_(self):
        if self.final_estimator_ is None:
            raise AttributeError(
                "This search result was created with refit=False and does not "
                "have a fitted best_estimator_."
            )
        return self.final_estimator_

    @property
    def best_params_(self) -> dict:
        return self.final_params

    @property
    def best_score_(self) -> float:
        return float(self.final_stage.best_score_)

    @property
    def random_search_history_(self) -> list[dict]:
        return combined_random_search_history(self.stages)

    @property
    def random_search_improvements_(self) -> list[dict]:
        return [
            record
            for record in self.random_search_history_
            if record["improved"]
        ]

    @property
    def bayesian_search_history_(self) -> list[dict]:
        if self.bayesian_stage is None:
            return []

        random_history = self.random_search_history_
        initial_best_score = -np.inf
        initial_best_validation_error = np.inf
        if random_history:
            initial_best_score = random_history[-1]["best_mean_test_score"]
            initial_best_validation_error = random_history[-1][
                "best_validation_error"
            ]

        return offset_bayesian_search_history(
            self.bayesian_stage.search_history_,
            iteration_offset=len(random_history),
            initial_best_score=initial_best_score,
            initial_best_validation_error=initial_best_validation_error,
        )


def make_param_distributions(
    n_components: int,
    *,
    alpha_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float] | list[tuple[float, float]],
    kernel_weight_bounds: tuple[float, float] = (0.0, 1.0),
    prefix: str = "",
    include_alpha: bool = True,
    include_gammas: bool = True,
    include_kernel_weights: bool = True,
    kernel_weight_distribution=None,
    n_terms: int | None = None,
) -> dict:
    if n_components <= 0:
        raise ValueError(f"n_components must be positive, got {n_components}.")

    n_terms = n_components if n_terms is None else n_terms
    param_distributions = {}
    if include_alpha:
        param_distributions[f"{prefix}alpha"] = loguniform(*alpha_bounds)
    if include_gammas:
        param_distributions[f"{prefix}gammas"] = LogUniformListBounds(
            _as_component_bounds(gamma_bounds, n_components)
        )
    if include_kernel_weights and n_terms > 1:
        _validate_kernel_weight_bounds(kernel_weight_bounds)
        param_distributions[f"{prefix}kernel_weights"] = (
            kernel_weight_distribution
            if kernel_weight_distribution is not None
            else SimplexWeightDistribution(n_terms)
        )

    return param_distributions


def _top_k_log_bounds(
    params: list[dict],
    value_getter,
    *,
    legal_bounds: tuple[float, float],
    padding_decades: float,
) -> tuple[float, float]:
    low, high = _validate_log_bounds("legal_bounds", legal_bounds)
    values = np.asarray([value_getter(param) for param in params], dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return low, high
    if padding_decades <= 0:
        raise ValueError(
            f"padding_decades must be positive, got {padding_decades}."
        )

    log_values = np.log10(values)
    new_low = max(low, 10.0 ** (float(np.min(log_values)) - padding_decades))
    new_high = min(high, 10.0 ** (float(np.max(log_values)) + padding_decades))
    if new_high <= new_low:
        return low, high

    return new_low, new_high


def _top_candidate_params(
    search,
    *,
    fraction: float,
    min_candidates: int,
) -> list[dict]:
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}.")
    if min_candidates <= 0:
        raise ValueError(f"min_candidates must be positive, got {min_candidates}.")

    scores = np.asarray(search.cv_results_["mean_test_score"], dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(scores))
    if finite_indices.size == 0:
        return [dict(search.best_params_)]

    n_top = min(
        finite_indices.size,
        max(min_candidates, int(np.ceil(finite_indices.size * fraction))),
    )
    ordered = finite_indices[np.argsort(scores[finite_indices])]
    top_indices = ordered[-n_top:]
    return [dict(search.cv_results_["params"][index]) for index in top_indices]


def _average_kernel_weights(
    params: list[dict],
    *,
    key: str,
    n_components: int,
) -> np.ndarray:
    weights = []
    for param in params:
        if key in param:
            weights.append(_normalize_weights(param[key], size=n_components))

    if not weights:
        return _uniform_weights(n_components)

    return _normalize_weights(np.mean(weights, axis=0), size=n_components)


def _validate_kernel_weight_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = bounds
    low = float(low)
    high = float(high)
    if low < 0 or high <= low:
        raise ValueError(
            "Expected 0 <= low < high for kernel_weight_bounds, "
            f"got {bounds}."
        )

    return low, high


def _normalize_weights(
    weights,
    *,
    size: int,
    min_value: float = 1e-12,
) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (size,):
        raise ValueError(f"Expected {size} weights, got shape {weights.shape}.")
    weights = np.maximum(weights, min_value)
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0 or not np.isfinite(weight_sum):
        return _uniform_weights(size)

    return weights / weight_sum


def _uniform_weights(size: int) -> np.ndarray:
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}.")
    return np.full(size, 1.0 / size, dtype=float)


def _validate_search_budget(n_components, n_iter_stage1, n_iter_stage2, n_iter_stage3, *,
                            n_trials_bayesian, bayesian_patience, history_batch_size, bayesian_rounds):
    if n_components <= 0:
        raise ValueError(f"n_components must be positive, got {n_components}.")

    for stage, n_iter in {1: n_iter_stage1, 2: n_iter_stage2}.items():
        if n_iter <= 0:
            raise ValueError(f"n_iter_stage{stage} must be positive, got {n_iter}.")
    if n_iter_stage3 < 0:
        raise ValueError(f"n_iter_stage3 must be non-negative, got {n_iter_stage3}.")
    if n_trials_bayesian is not None and n_trials_bayesian < 0:
        raise ValueError(
            f"n_trials_bayesian must be non-negative, got {n_trials_bayesian}."
        )
    if bayesian_patience is not None and bayesian_patience <= 0:
        raise ValueError(
            "bayesian_patience must be positive when set, "
            f"got {bayesian_patience}."
        )

    if type(history_batch_size) is not int or history_batch_size <= 0:
        raise ValueError("history_batch_size must be a positive integer.")
    if type(bayesian_rounds) is not int or bayesian_rounds <= 0:
        raise ValueError("bayesian_rounds must be a positive integer.")
    if n_trials_bayesian and bayesian_rounds > n_trials_bayesian:
        raise ValueError("Bayesian rounds cannot exceed the positive total trial cap.")


def _prepare_search_cache(
    estimator, X, y, cv, *, enabled, using_nystrom, mixture, search_output_dir,
    n_components, block_size, dtype, n_jobs, memory_fraction, storage,
    cached_scoring_backend, pytorch_device, pytorch_devices, stage_clock,
):
    """Build the training and scoring caches and record the cost of this stage."""
    if not enabled:
        return None, None, (0.0, 0.0, "Distance Matrix Pre-Caching (Skipped)")

    start = stage_clock()
    backend = dict(cached_scoring_backend=cached_scoring_backend, pytorch_device=pytorch_device,
                   pytorch_devices=pytorch_devices, dtype=dtype)
    options = dict(n_components=n_components, block_size=block_size, n_jobs=n_jobs,
                   memory_fraction=memory_fraction, **backend)
    if using_nystrom:
        distance_cache = _maybe_build_nystrom_distance_cache(estimator, X, y, cv, **options)
        scoring_cache = distance_cache
        label = "Nyström Landmark Distance Pre-Caching"
    else:
        distance_cache = _maybe_build_distance_cache(
            estimator, X, y, cv, exclude_constant_blocks=mixture, storage=storage, **options,
        )
        scoring_cache = _prepare_scoring_distance_cache(distance_cache, **backend)
        label = "Distance Matrix Pre-Caching"
    if getattr(estimator, "readout", None) is not None and search_output_dir is not None:
        if distance_cache is None:
            raise ValueError("Extensive readout evidence requires the exact distance cache")
        from composite_krr.data.readout import save_cv_readouts
        save_cv_readouts(distance_cache, search_output_dir)
    end = stage_clock()
    if distance_cache is None:
        label += " (Unavailable)"
    time_log.info("Kernel cache preparation completed in %s.", time_dif(start, end))
    return distance_cache, scoring_cache, (start, end, label)


def _fit_random_stages(
    estimator, X, y, *, n_components, n_terms, prefix, alpha_bounds, gamma_prior_bounds,
    component_gamma_bounds, kernel_weight_bounds, n_iter_stage1, n_iter_stage2, n_iter_stage3,
    refine_decades, top_k_fraction, top_k_min_candidates, top_k_padding_decades,
    stage3_weight_concentration, multistart, random_state, journal, stage_clock, fit_options,
):
    """Run the broad search, local branches and optional top-k refinement in order."""
    stage1_estimator = _clone_with_params(
        estimator,
        prefix=prefix,
        kernel_weights=_uniform_weights(n_terms).tolist(),
    )
    logger.warning(
        "Beginning Stage 1 broad alpha/gamma scale search with equal "
        f"weights. [{n_iter_stage1} iterations]"
    )
    time_stage1_start = stage_clock()
    stage1 = _fit_search(
        stage1_estimator,
        X,
        y,
        journal=journal,
        param_distributions=make_param_distributions(
            n_components,
            n_terms=n_terms,
            alpha_bounds=alpha_bounds,
            gamma_bounds=gamma_prior_bounds,
            prefix=prefix,
            include_kernel_weights=False,
        ),
        n_iter=n_iter_stage1,
        random_state=random_state,
        stage_name="Stage 1",
        **fit_options,
    )
    time_stage1_end = stage_clock()
    time_log.info(f"Stage 1 completed in {time_dif(time_stage1_start, time_stage1_end)}.")

    stage1_best_params = _complete_unprefixed_params_from_search(
        stage1,
        n_components=n_components,
    )
    time_stage2_start = stage_clock()
    local_trials = n_iter_stage2 // 3 if multistart else n_iter_stage2

    def fit_local(center, seed, name):
        stage2_alpha_bounds = _narrow_log_bounds_around(
            center["alpha"],
            alpha_bounds,
            refine_decades,
        )
        stage2_gamma_bounds = [
            _narrow_log_bounds_around(gamma, legal_bounds, refine_decades)
            for gamma, legal_bounds in zip(
                center["gammas"],
                component_gamma_bounds,
            )
        ]

        logger.warning(
            "Beginning Stage 2 local alpha/gamma search with simplex weights. "
            f"[{local_trials} iterations]"
        )
        return _fit_search(
            estimator,
            X,
            y,
            journal=journal,
            param_distributions=make_param_distributions(
                n_components,
                n_terms=n_terms,
                alpha_bounds=stage2_alpha_bounds,
                gamma_bounds=stage2_gamma_bounds,
                kernel_weight_bounds=kernel_weight_bounds,
                prefix=prefix,
            ),
            n_iter=local_trials,
            random_state=seed,
            stage_name=name,
            **fit_options,
        )

    starts = []
    local_stages = []
    if multistart:
        from composite_krr.kernels.families import diverse_starts
        starts = diverse_starts(stage1, prefix)
        if journal:
            journal.append(dict(event="diverse_starts", stage1_trials=[i + 1 for i in starts]))
        for branch, index in enumerate(starts):
            center = {k.removeprefix(prefix): v for k, v in stage1.cv_results_["params"][index].items()}
            local_stages.append(fit_local(center, _branch_seed(random_state, branch), f"Local {branch+1}"))
    else:
        local_stages.append(fit_local(stage1_best_params, random_state, "Stage 2"))
    stage2 = local_stages[0]
    time_stage2_end = stage_clock()
    time_log.info(f"Stage 2 completed in {time_dif(time_stage2_start, time_stage2_end)}.")

    if n_iter_stage3 > 0:
        stage2_top_params = _top_candidate_params(
            stage2,
            fraction=top_k_fraction,
            min_candidates=top_k_min_candidates,
        )
        stage3_alpha_bounds = _top_k_log_bounds(
            stage2_top_params,
            lambda params: params[f"{prefix}alpha"],
            legal_bounds=alpha_bounds,
            padding_decades=top_k_padding_decades,
        )
        stage3_gamma_bounds = [
            _top_k_log_bounds(
                stage2_top_params,
                lambda params, component_index=component_index: (
                    params[f"{prefix}gammas"][component_index]
                ),
                legal_bounds=component_gamma_bounds[component_index],
                padding_decades=top_k_padding_decades,
            )
            for component_index in range(n_components)
        ]
        stage3_weight_distribution = None
        if n_terms > 1:
            stage3_weight_distribution = SimplexWeightDistribution(
                n_terms,
                center=_average_kernel_weights(
                    stage2_top_params,
                    key=f"{prefix}kernel_weights",
                    n_components=n_terms,
                ),
                concentration=stage3_weight_concentration,
            )

        logger.warning(
            "Beginning Stage 3 top-k alpha/gamma refinement with centered "
            f"simplex weights. [{n_iter_stage3} iterations]"
        )
        time_stage3_start = stage_clock()
        stage3 = _fit_search(
            estimator,
            X,
            y,
            journal=journal,
            param_distributions=make_param_distributions(
                n_components,
                n_terms=n_terms,
                alpha_bounds=stage3_alpha_bounds,
                gamma_bounds=stage3_gamma_bounds,
                kernel_weight_bounds=kernel_weight_bounds,
                prefix=prefix,
                kernel_weight_distribution=stage3_weight_distribution,
            ),
            n_iter=n_iter_stage3,
            random_state=random_state,
            stage_name="Stage 3",
            **fit_options,
        )
        time_stage3_end = stage_clock()
        time_log.info(f"Stage 3 completed in {time_dif(time_stage3_start, time_stage3_end)}.")
        stage3_timing_label = "Training: Stage III"
    else:
        logger.warning("Skipping Stage 3 because n_iter_stage3 is 0.")
        time_stage3_start = 0.0
        time_stage3_end = 0.0
        stage3 = None
        stage3_timing_label = "Training: Stage III (Skipped)"

    timings = [
        (time_stage1_start, time_stage1_end, "Training: Stage I"),
        (time_stage2_start, time_stage2_end, "Training: Stage II"),
        (time_stage3_start, time_stage3_end, stage3_timing_label),
    ]
    return stage1, local_stages, stage3, starts, timings


def staged_random_search_cv(
    estimator,
    X,
    y,
    *,
    n_components: int,
    alpha_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float],
    kernel_weight_bounds: tuple[float, float] = (0.0, 1.0),
    n_iter_stage1: int,
    n_iter_stage2: int,
    n_iter_stage3: int,
    scoring: str,
    cv,
    random_state=None,
    n_jobs=None,
    random_search_blas_threads: int | None = 1,
    refit=True,
    prefix: str = "",
    n_trials_bayesian: int | None = None,
    bayesian_timeout: float | None = None,
    bayesian_patience: int | None = None,
    use_distance_cache: bool = True,
    distance_block_size: int = 1024,
    distance_dtype: np.dtype | type | str = np.float64,
    distance_cache_n_jobs: int | None = -1,
    distance_cache_memory_fraction: float = 0.80,
    distance_cache_storage: str = "device",
    gamma_prior_max_samples: int | None = None,
    gamma_prior_decades: float = 2.5,
    refine_decades: float = 1.0,
    top_k_fraction: float = 0.20,
    top_k_min_candidates: int = 3,
    top_k_padding_decades: float = 0.5,
    stage3_weight_concentration: float = 25.0,
    bayesian_refine_decades: float = 0.3,
    bayesian_rounds: int = 1,
    bayesian_recenter: bool = True,
    bayesian_reuse_observations: bool = False,
    bayesian_weight_logit_radius: float = 1.5,
    bayesian_min_delta_absolute: float = 0.0,
    bayesian_min_delta_relative: float = 0.0,
    sampler_options: dict | None = None,
    history_batch_size: int = 32,
    search_output_dir=None,
    search_context: dict | None = None,
    search_clock=None,
    kernel_family_cv: bool = False,
    kernel_family_candidates=None,
    family_schedule=None,
    task_couplings=None,
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
    pytorch_candidate_batch_size: int = 1,
    bayesian_batch_size: int = 1,
    stage_clock=perf_counter,
) -> StagedRandomSearchResult:
    _validate_search_budget(
        n_components, n_iter_stage1, n_iter_stage2, n_iter_stage3,
        n_trials_bayesian=n_trials_bayesian, bayesian_patience=bayesian_patience,
        history_batch_size=history_batch_size, bayesian_rounds=bayesian_rounds,
    )
    if kernel_family_candidates is not None and not kernel_family_cv:
        raise ValueError("kernel_family_candidates requires kernel_family_cv=True.")
    if family_schedule is not None:
        from composite_krr.config.schema import FamilySchedule
        family_schedule = FamilySchedule.model_validate(family_schedule)
        if not kernel_family_cv or kernel_term_count(extract_regressor(estimator), n_components) != n_components:
            raise ValueError("Family schedules require kernel_family_cv and additive blocks.")
    multistart = family_schedule is not None and family_schedule.mode == "multistart"
    dense_bayesian_trials = n_trials_bayesian
    if kernel_family_cv:
        if is_nystrom_regressor(extract_regressor(estimator)) or not use_distance_cache:
            raise ValueError("Kernel-family CV requires cached exact KRR.")
        from composite_krr.config.schema import family_search_options
        initial = resolve_sequence("kernel_types", extract_regressor(estimator).kernel_types, n_components, "rbf")
        options = family_search_options(initial, kernel_family_candidates)
        dense_bayesian_trials = (dense_bayesian_trials or 0) - 3 * n_components * (len(options) - 1)
        if family_schedule:
            dense_bayesian_trials = family_schedule.continuous_budget(
                n_components, len(options), (n_iter_stage1, n_iter_stage2, n_iter_stage3),
                n_trials_bayesian or 0, bayesian_rounds, bayesian_timeout, bayesian_patience)
        if dense_bayesian_trials < bayesian_rounds:
            raise ValueError("Kernel-family CV must leave one trial per Bayesian round.")
    from composite_krr.config.schema import TPESamplerConfig
    sampler_options = TPESamplerConfig.model_validate(sampler_options or {}).model_dump()
    settings = {
        "optimizer_seed": random_state, "n_components": n_components,
        "alpha_bounds": alpha_bounds, "gamma_bounds": gamma_bounds,
        "gamma_prior_max_samples": gamma_prior_max_samples,
        "gamma_prior_decades": gamma_prior_decades, "refine_decades": refine_decades,
        "top_k_fraction": top_k_fraction, "top_k_min_candidates": top_k_min_candidates,
        "top_k_padding_decades": top_k_padding_decades,
        "stage3_weight_concentration": stage3_weight_concentration,
        "history_batch_size": history_batch_size,
        "random_trials": [n_iter_stage1, n_iter_stage2, n_iter_stage3],
        "bayesian_trials": n_trials_bayesian, "bayesian_timeout": bayesian_timeout,
        "bayesian_patience": bayesian_patience,
        "bayesian_refine_decades": bayesian_refine_decades,
        "bayesian_rounds": bayesian_rounds,
        "bayesian_recenter": bayesian_recenter,
        "bayesian_reuse_observations": bayesian_reuse_observations,
        "bayesian_weight_logit_radius": bayesian_weight_logit_radius,
        "bayesian_min_delta_absolute": bayesian_min_delta_absolute,
        "bayesian_min_delta_relative": bayesian_min_delta_relative,
        "sampler": sampler_options, "scoring": str(scoring),
        "backend": cached_scoring_backend, "distance_dtype": str(distance_dtype),
        "random_candidate_batch_size": pytorch_candidate_batch_size,
        "bayesian_batch_size": bayesian_batch_size,
    }
    if task_couplings is not None:
        task_couplings = sorted(task_couplings)
        if (not task_couplings or task_couplings[0] != 0 or len(task_couplings) != len(set(task_couplings))
                or not all(np.isfinite(s) and 0 <= s <= 1 for s in task_couplings)):
            raise ValueError("task_couplings must be distinct strengths in [0, 1] including zero.")
        if getattr(extract_regressor(estimator), "task_coupling", 0.) != 0:
            raise ValueError("The coupling grid requires an uncoupled starting estimator.")
        settings["task_couplings"] = task_couplings
    if kernel_family_cv:
        if family_schedule:
            settings["family_schedule"] = family_schedule.model_dump()
        settings.update(kernel_family_cv=True, dense_bayesian_trials=dense_bayesian_trials)
        if kernel_family_candidates is not None:
            settings["kernel_family_candidates"] = list(options)
    manager = (SearchJournal(search_output_dir, settings=settings, context=search_context)
               if search_output_dir is not None else nullcontext(None))
    with manager as journal:
        regressor = extract_regressor(estimator)
        n_terms = kernel_term_count(regressor, n_components)
        using_nystrom = is_nystrom_regressor(regressor)
        from composite_krr.cv.memory import mark
        mixture = search_clock is not None and (
            search_clock.arm == "g3" or search_clock.arm.startswith("g4"))
        mark("cache")
        distance_cache, scoring_distance_cache, cache_timing = _prepare_search_cache(
            estimator, X, y, cv, enabled=use_distance_cache, using_nystrom=using_nystrom,
            mixture=mixture, search_output_dir=search_output_dir, n_components=n_components,
            block_size=distance_block_size, dtype=distance_dtype, n_jobs=distance_cache_n_jobs,
            memory_fraction=distance_cache_memory_fraction, storage=distance_cache_storage,
            cached_scoring_backend=cached_scoring_backend, pytorch_device=pytorch_device,
            pytorch_devices=pytorch_devices, stage_clock=stage_clock,
        )

        mark("bandwidth")
        time_gamma_start = stage_clock()
        component_gamma_bounds = _as_component_bounds(gamma_bounds, n_components)
        source_blocks = tuple(range(n_components))
        if mixture and distance_cache is not None:
            source_blocks = distance_cache.source_blocks
            component_gamma_bounds = [component_gamma_bounds[i] for i in source_blocks]
            excluded = [i for i in range(n_components) if i not in source_blocks]
            names = resolve_sequence("names", regressor.names, n_components, "desc")
            selection = dict(active_blocks=list(source_blocks), excluded_blocks=excluded,
                             excluded_ids=[names[i] for i in excluded])
            if excluded:
                logger.info("Excluded constant training blocks %s", selection["excluded_ids"])
            if journal is not None:
                journal.settings["kernel_block_selection"] = selection
                journal.append(dict(event="kernel_block_selection", **selection))
        gamma_centers = []
        gamma_prior_bounds = estimate_gamma_bounds(
            estimator,
            X,
            n_components=len(source_blocks),
            legal_gamma_bounds=component_gamma_bounds,
            decades=gamma_prior_decades,
            distance_cache=scoring_distance_cache if distance_cache_storage == "host" else distance_cache,
            dtype=distance_dtype,
            block_size=distance_block_size,
            max_samples=gamma_prior_max_samples,
            centers_out=gamma_centers,
            random_state=random_state,
            journal=journal,
        )
        time_gamma_end = stage_clock()
        time_log.debug("Bandwidth prior estimation completed in %s.", time_dif(time_gamma_start, time_gamma_end))

        scoring_distance_cache = cache_with_task_coupling(
            scoring_distance_cache, getattr(regressor, "task_coupling", 0.))
        if search_clock is not None:
            search_clock.start(scoring_distance_cache)
        build_alternate = None
        if kernel_family_cv or (search_clock is not None and search_clock.arm not in ("control", "g1", "g1_adaptive")):
            from sklearn.model_selection import check_cv
            # Reuse the actual ordered folds, including for stateful splitters.
            splits = [(fold.train_indices, fold.validation_indices) for fold in distance_cache.folds]
            frozen_cv = check_cv(splits)
            blocks = np.asarray(X, dtype=object)

            metadata = {key: getattr(scoring_distance_cache, key) for key in
                        ("names", "normalizations", "pca_components", "pca_whiten")}
            # Keep the incumbent and one alternate block. Winning distances replace
            # their predecessors before preparing the next block, including on CUDA.
            def build_alternate(index, family, *, fold_index=None):
                source_index = source_blocks[index]
                alternate = build_distance_cache(
                    blocks[:, source_index:source_index + 1], y,
                    frozen_cv if fold_index is None else check_cv([splits[fold_index]]),
                    names=[metadata["names"][index]], kernel_types=[family],
                    normalizations=[metadata["normalizations"][index]],
                    pca_components=[metadata["pca_components"][index]],
                    pca_whiten=[metadata["pca_whiten"][index]],
                    block_size=distance_block_size, dtype=distance_dtype, n_jobs=distance_cache_n_jobs,
                    memory_fraction=distance_cache_memory_fraction, storage=distance_cache_storage,
                    distance_backend=normalize_cached_scoring_backend(cached_scoring_backend),
                    pytorch_device=pytorch_device, pytorch_devices=pytorch_devices,
                )
                return _prepare_scoring_distance_cache(
                    alternate, cached_scoring_backend=cached_scoring_backend, pytorch_device=pytorch_device,
                    pytorch_devices=pytorch_devices, dtype=distance_dtype,
                )

        if search_clock is not None:
            if search_clock.arm != "control":
                optimizer_options = {}
                if search_clock.arm.startswith("g4"):
                    from g4 import optimize
                    optimizer_options["gamma_centers"] = gamma_centers
                else:
                    from g1 import optimize
                start = stage_clock()
                # Transfer ownership so superseded GPU distances can be released during G2.
                pending_cache = [scoring_distance_cache]
                distance_cache = scoring_distance_cache = None
                stage = optimize(pending_cache.pop(), alpha_bounds, gamma_prior_bounds,
                                 component_gamma_bounds, random_state, prefix, journal, search_clock,
                                 build_alternate=build_alternate, source_blocks=source_blocks, **optimizer_options)
                search_clock.finish(journal)
                mark("refit")
                timings = [cache_timing,
                           (time_gamma_start, time_gamma_end, "Training: Bandwidth Prior Estimation"),
                           (start, stage_clock(), f"Training: {stage.stage_name} search")]
                final_params = stage.best_params_
                if search_clock.arm == "g3" or search_clock.arm.startswith("g4"):
                    from g3 import prune_mixture
                    final_params = prune_mixture(final_params, prefix)
                return _finish_search(stage, estimator, X, y, final_params, refit,
                                      cached_scoring_backend, stage_clock, timings, journal,
                                      stage1=stage, stage2=None, stage3=None)
        stage1, local_stages, stage3, starts, random_timings = _fit_random_stages(
            estimator, X, y, n_components=n_components, n_terms=n_terms, prefix=prefix,
            alpha_bounds=alpha_bounds, gamma_prior_bounds=gamma_prior_bounds,
            component_gamma_bounds=component_gamma_bounds, kernel_weight_bounds=kernel_weight_bounds,
            n_iter_stage1=n_iter_stage1, n_iter_stage2=n_iter_stage2, n_iter_stage3=n_iter_stage3,
            refine_decades=refine_decades, top_k_fraction=top_k_fraction,
            top_k_min_candidates=top_k_min_candidates, top_k_padding_decades=top_k_padding_decades,
            stage3_weight_concentration=stage3_weight_concentration, multistart=multistart,
            random_state=random_state, journal=journal, stage_clock=stage_clock,
            fit_options=dict(
                scoring=scoring,
                cv=cv,
                n_jobs=n_jobs,
                blas_threads=random_search_blas_threads,
                refit=False,
                distance_cache=scoring_distance_cache,
                cached_scoring_backend=cached_scoring_backend,
                pytorch_device=pytorch_device,
                pytorch_devices=pytorch_devices,
                pytorch_candidate_batch_size=pytorch_candidate_batch_size,
            ),
        )
        stage2 = local_stages[0]
        best_random_stage = _best_search_stage([stage1, *local_stages, stage3])
        final_params = _complete_prefixed_params_from_search(
            best_random_stage,
            prefix=prefix,
            n_components=n_components,
        )

        timings = [
            cache_timing,
            (time_gamma_start, time_gamma_end, "Training: Bandwidth Prior Estimation"),
            *random_timings,
        ]

        random_result = StagedRandomSearchResult(
            stage1=stage1,
            stage2=stage2,
            stage3=stage3,
            final_params=final_params,
            timings=timings
        )
        log_random_search_improvements(random_result, scoring=scoring, logger=logger)

        ordered = [stage1, *local_stages] if family_schedule else []
        family_stages = []
        original_estimator = estimator
        bayes_score = best_random_stage.best_score_
        reuse_random = bayesian_reuse_observations
        if kernel_family_cv:
            from composite_krr.kernels.families import search_block
            start = stage_clock()
            initial_types = scoring_distance_cache.kernel_types
            distance_cache = None

            def fit_flip(name, cache, candidates):
                trial_estimator = _clone_with_params(estimator, prefix=prefix, kernel_types=cache.kernel_types)
                return _fit_search(trial_estimator, X, y, journal=journal, n_components=n_components,
                    param_distributions=candidates, n_iter=len(candidates), scoring=scoring, cv=frozen_cv,
                    random_state=random_state, n_jobs=n_jobs, blas_threads=random_search_blas_threads,
                    refit=False, stage_name=f"Kernel family: {name}", distance_cache=cache,
                    cached_scoring_backend=cached_scoring_backend, pytorch_device=pytorch_device,
                    pytorch_devices=pytorch_devices, pytorch_candidate_batch_size=pytorch_candidate_batch_size,
                    allow_no_winner=True)

            def sweep(params, score, indices, label):
                nonlocal scoring_distance_cache
                centers = _gamma_centers_from_distance_cache(scoring_distance_cache, component_gamma_bounds)
                for index in indices:
                    scoring_distance_cache, params, score, stages = search_block(
                        scoring_distance_cache, index, params, score, component_gamma_bounds[index],
                        centers[index], options, prefix=prefix, fit=fit_flip, build=build_alternate,
                        adaptive=family_schedule is not None)
                    family_stages.extend(stages)
                    if family_schedule:
                        ordered.extend(stages)
                types = list(scoring_distance_cache.kernel_types)
                reuse = bayesian_reuse_observations and types == list(initial_types)
                if journal:
                    journal.append(dict(event="kernel_family_selected", kernel_types=types,
                                        score=score, reuse_fixed_family_observations=reuse,
                                        sweep=label, blocks=list(indices)))
                return params, score, types

            def restore(types):
                nonlocal scoring_distance_cache
                from composite_krr.kernels.families import restore_block
                for i, family in enumerate(types):
                    if family != scoring_distance_cache.kernel_types[i]:
                        scoring_distance_cache = restore_block(scoring_distance_cache, i, family, build_alternate)

            if not family_schedule:
                final_params, bayes_score, types = sweep(final_params, bayes_score, range(n_components), 1)
                estimator = _clone_with_params(estimator, prefix=prefix, kernel_types=types)
                reuse_random = reuse_random and types == list(initial_types)
                timings.append((start, stage_clock(), "Training: Kernel family CV and alternate distances"))

        def refine(model, params, score, trials, rounds, seed, name, observations):
            return _fit_bayesian_rounds(
                model,
                X,
                y,
                n_components=n_components,
                alpha_bounds=alpha_bounds,
                gamma_bounds=component_gamma_bounds,
                rounds=rounds,
                recenter=bayesian_recenter,
                reuse_observations=bayesian_reuse_observations,
                initial_observations=observations, observation_output=observations,
                refine_decades=bayesian_refine_decades,
                initial_score=score,
                kernel_weight_bounds=kernel_weight_bounds,
                initial_params=params,
                journal=journal,
                sampler_options=sampler_options,
                min_delta_absolute=bayesian_min_delta_absolute,
                min_delta_relative=bayesian_min_delta_relative,
                scoring=scoring,
                cv=cv,
                random_state=seed,
                n_jobs=n_jobs,
                blas_threads=random_search_blas_threads,
                timeout=bayesian_timeout,
                patience=bayesian_patience,
                n_trials=trials,
                prefix=prefix,
                stage_name=name,
                refit=False,
                distance_cache=scoring_distance_cache,
                kernel_weight_logit_radius=bayesian_weight_logit_radius,
                cached_scoring_backend=cached_scoring_backend,
                pytorch_device=pytorch_device,
                pytorch_devices=pytorch_devices,
                pytorch_candidate_batch_size=pytorch_candidate_batch_size,
                bayesian_batch_size=bayesian_batch_size,
            )

        bayesian_stage = None
        if family_schedule:
            from composite_krr.kernels.families import run_schedule
            def tune(params, score, types, trials, rounds, index, observations):
                model = _clone_with_params(estimator, prefix=prefix, kernel_types=types)
                result = refine(model, params, score, trials, rounds, _branch_seed(random_state, index),
                                f"Bayes {index+1}", observations)
                ordered.append(result)
                return result

            bayesian_stage = run_schedule(
                family_schedule, stage1, local_stages, starts if multistart else [stage1.best_index_],
                initial_types, dense_bayesian_trials, prefix, sweep, restore, tune, journal,
                _random_stage_observations([stage1, *local_stages], n_components=n_components, prefix=prefix)
                if reuse_random else None)
            timings.append((start, stage_clock(), "Training: Adaptive family CV and Bayesian refinement"))
        elif dense_bayesian_trials:
            time_bayes_start = stage_clock()
            bayesian_stage = refine(estimator, final_params, bayes_score, dense_bayesian_trials,
                                    bayesian_rounds, random_state, "Bayesian search",
                                    _random_stage_observations([stage1, stage2, stage3],
                                        n_components=n_components, prefix=prefix) if reuse_random else None)
            time_bayes_end:float = stage_clock()
            time_log.info(f"Final stage completed in {time_dif(time_bayes_start, time_bayes_end)}.")

            timings.append((time_bayes_start, time_bayes_end, "Training: Stage IV"))
        else:
            timings.append((0., 0., "Training: Stage IV (Skipped)"))

        selected_stage = _best_search_stage(
            ordered or [
                stage
                for stage in (stage1, stage2, stage3, *family_stages, bayesian_stage)
                if stage is not None
            ]
        )
        final_params = _complete_prefixed_params_from_search(
            selected_stage,
            prefix=prefix,
            n_components=n_components,
        )
        if kernel_family_cv:
            final_params[prefix + "kernel_types"] = resolve_sequence(
                "kernel_types", extract_regressor(selected_stage.estimator).kernel_types, n_components, "rbf")
        coupling_stage = None
        if task_couplings is not None:
            # Scalar targets have no cross-task covariance.
            strengths = task_couplings if np.asarray(y).reshape(len(y), -1).shape[1] > 1 else [0.]
            start = stage_clock()
            coupling_stage = _fit_search(
                clone(estimator).set_params(**final_params), X, y,
                param_distributions={f"{prefix}task_coupling": strengths},
                n_iter=len(strengths), scoring=scoring, cv=cv, random_state=random_state,
                n_jobs=n_jobs, blas_threads=random_search_blas_threads, refit=False,
                stage_name="Task coupling", journal=journal, n_components=n_components,
                distance_cache=scoring_distance_cache, cached_scoring_backend=cached_scoring_backend,
                pytorch_device=pytorch_device, pytorch_devices=pytorch_devices,
                pytorch_candidate_batch_size=pytorch_candidate_batch_size,
            )
            timings.append((start, stage_clock(), "Training: Task Coupling"))
            selected_stage = _best_search_stage([selected_stage, coupling_stage])
            final_params[f"{prefix}task_coupling"] = (
                coupling_stage.best_params_[f"{prefix}task_coupling"] if selected_stage is coupling_stage else 0.)
        elif getattr(regressor, "task_coupling", 0.):
            final_params[f"{prefix}task_coupling"] = regressor.task_coupling
        if search_clock is not None:
            search_clock.finish(journal)
        if refit and (distance_cache is not None or scoring_distance_cache is not None):
            start = stage_clock()
            distance_cache = scoring_distance_cache = None
            timings.append((start, stage_clock(), "Training: Distance Cache Reference Release"))
        return _finish_search(
            selected_stage, original_estimator, X, y, final_params, refit,
            cached_scoring_backend, stage_clock, timings, journal,
            stage1=stage1, stage2=stage2, stage3=stage3, bayesian_stage=bayesian_stage,
            coupling_stage=coupling_stage, family_stages=tuple(family_stages),
            extra_local_stages=tuple(local_stages[1:]), ordered_stages=tuple(ordered),
        )


def _finish_search(selected_stage, original_estimator, X, y, final_params, refit,
                   cached_scoring_backend, stage_clock, timings, journal, **stages):
    final_estimator = None
    if refit:
        timings.extend(_release_cached_scoring_memory(
            cached_scoring_backend=cached_scoring_backend, stage_clock=stage_clock,
        ))
        time_log.info("Beginning final model refit.")
        start = stage_clock()
        final_estimator = _fit_final_estimator_from_stage(
            selected_stage,
            original_estimator,
            X,
            y,
            final_params=final_params,
        )
        end = stage_clock()
        timings.append((start, end, "Training: Final Refit"))
        time_log.info("Final model refit completed in %s.", time_dif(start, end))
    logger.debug(
        "Selected %s as final model with CV score %.6g.",
        getattr(selected_stage, "stage_name", "Bayesian search"),
        selected_stage.best_score_,
    )

    evidence = None
    if journal is not None:
        start = stage_clock()
        evidence = journal.finish(selected={
            "stage": getattr(selected_stage, "stage_name", "Bayesian search"),
            "score": float(selected_stage.best_score_),
            "params": final_params,
        })
        timings.append((start, stage_clock(), "Training: Search Journal Finalization"))
    return StagedRandomSearchResult(
        search_evidence_=evidence,
        final_params=final_params, timings=timings, final_estimator_=final_estimator, **stages,
    )


def _branch_seed(seed, index):
    if not index or seed is None:
        return seed
    return int(np.random.SeedSequence([seed, 0xADE, index]).generate_state(1)[0])


def _fit_bayesian_rounds(
    estimator, X, y, *, initial_params, initial_score, n_components,
    alpha_bounds, gamma_bounds, rounds, refine_decades, n_trials,
    prefix, random_state, timeout, stage_name,
    recenter=True, reuse_observations=False, initial_observations=None, observation_output=None, **kwargs,
):
    """Recenter only within this independent run, under one total trial/time cap."""
    incumbent = dict(initial_params)
    incumbent_score = initial_score
    results = []
    observations = list(initial_observations or []) if reuse_observations else None
    started = perf_counter()
    for index in range(rounds):
        remaining = None if timeout is None else max(0., timeout - (perf_counter() - started))
        # Always permit the first call to preserve the legacy timeout path.
        if index and remaining is not None and remaining <= 0:
            break
        center = {k.removeprefix(prefix): v for k, v in (incumbent if recenter else initial_params).items()}
        seed = random_state
        if index and isinstance(random_state, int):
            seed = int(np.random.SeedSequence([random_state, index]).generate_state(1)[0])
        round_name=stage_name if rounds == 1 else f'{stage_name} round {index + 1}/{rounds}'
        result = fit_bayesian_search(
            estimator, X, y, initial_params=incumbent, n_components=n_components,
            alpha_bounds=_narrow_log_bounds_around(center['alpha'], alpha_bounds, refine_decades),
            gamma_bounds=[_narrow_log_bounds_around(g, legal, refine_decades)
                          for g, legal in zip(center['gammas'], gamma_bounds)],
            kernel_weight_center=center['kernel_weights'],
            observations=observations,
            n_trials=n_trials // rounds + int(index < n_trials % rounds),
            prefix=prefix, random_state=seed, timeout=timeout if rounds == 1 else remaining,
            stage_name=round_name,
            **kwargs,
        )
        results.append(result)
        if observations is not None:
            trials = result.study.get_trials(deepcopy=False)
            imported = sum(bool(trial.user_attrs.get("reused_observation")) for trial in trials)
            for trial in trials:
                if trial.user_attrs.get('reused_observation') or trial.value is None:
                    continue
                from search_bayes import _params_from_bayesian_trial
                observations.append(dict(
                    params=_params_from_bayesian_trial(trial.params,n_components=n_components,
                                                       n_terms=len(center['kernel_weights'])),
                    split_scores=trial.user_attrs.get('split_scores',[]),
                    source_stage=round_name,source_trial=trial.number+1-imported))
        if result.best_score_ > incumbent_score:
            incumbent, incumbent_score = dict(result.best_params_), result.best_score_
    if observation_output is not None and observations is not None:
        observation_output[:] = observations
    if len(results) == 1:
        return results[0]
    history = []
    for index, result in enumerate(results, start=1):
        for record in result.search_history_:
            history.append(dict(record, round=index, round_iteration=record['iteration'],
                                iteration=len(history) + 1))
    best = max(results, key=lambda r: r.best_score_)
    return replace(best, search_history_=history, round_results_=tuple(results), stage_name=stage_name)


def _random_stage_observations(stages, *, n_components, prefix):
    """Retain actual raw candidates and scores; this function has no file input."""
    observations=[]
    for stage in stages:
        if stage is None:
            continue
        base=_complete_unprefixed_params_from_estimator(stage.estimator,n_components=n_components)
        for index,candidate in enumerate(stage.cv_results_['params']):
            params=base|{k.removeprefix(prefix):v for k,v in candidate.items()}
            scores=[stage.cv_results_[f'split{i}_test_score'][index] for i in range(stage.n_splits_)]
            observations.append(dict(params=params,split_scores=scores,
                source_stage=stage.stage_name,source_trial=index+1))
    return observations


def _fit_search(estimator, X, y, *, journal=None, n_components=None, **kwargs):
    stage = None
    if journal is not None:
        distributions = kwargs["param_distributions"]
        if n_components is None:
            n_components = len(next(v.bounds for v in distributions.values() if hasattr(v, "bounds")))
        stage = journal.stage(kwargs["stage_name"], requested_trials=kwargs["n_iter"],
                              bounds=({"fixed_candidates": len(distributions)} if isinstance(distributions, list)
                                      else {k: describe_distribution(v) for k, v in distributions.items()}),
                              estimator=estimator, n_components=n_components)
    try:
        result = _fit_search_impl(estimator, X, y, stage_recorder=stage, **kwargs)
    except Exception as exc:
        if stage is not None:
            stage.finish(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    if stage is not None:
        stage.finish(stop_reason="trial_limit")
    return result


def _fit_search_impl(
    estimator,
    X,
    y,
    *,
    param_distributions: dict,
    n_iter: int,
    scoring: str,
    cv,
    random_state=None,
    n_jobs=None,
    blas_threads: int | None = 1,
    refit=True,
    stage_name: str = "Random search",
    stage_recorder=None,
    allow_no_winner=False,
    distance_cache=None,
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
    pytorch_candidate_batch_size: int = 1,
):
    if distance_cache is None:
        return _fit_random_search(
            estimator,
            X,
            y,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            random_state=random_state,
            n_jobs=n_jobs,
            refit=refit,
            stage_name=stage_name,
            stage_recorder=stage_recorder,
        )

    return _fit_cached_random_search(
        estimator,
        X,
        y,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        blas_threads=blas_threads,
        refit=refit,
        stage_name=stage_name,
        stage_recorder=stage_recorder, allow_no_winner=allow_no_winner,
        distance_cache=distance_cache,
        cached_scoring_backend=cached_scoring_backend,
        pytorch_device=pytorch_device,
        pytorch_devices=pytorch_devices,
        pytorch_candidate_batch_size=pytorch_candidate_batch_size,
    )


def _fit_random_search(
    estimator,
    X,
    y,
    *,
    param_distributions: dict,
    n_iter: int,
    scoring: str,
    cv,
    random_state=None,
    n_jobs=None,
    refit=True,
    stage_name: str = "Random search",
    stage_recorder=None,
) -> RandomizedSearchCV:
    if not param_distributions:
        raise ValueError("param_distributions must contain at least one parameter.")

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        refit=refit,
    )
    search.stage_name = stage_name
    started = perf_counter()
    search.fit(X, y)
    if stage_recorder is not None:
        scores = np.column_stack([search.cv_results_[f"split{i}_test_score"]
                                  for i in range(search.n_splits_)])
        stage_recorder.random_batch(search.cv_results_["params"], scores,
                                    seconds=perf_counter() - started)
    attach_random_search_history(search, scoring=scoring)
    return search


def _fit_cached_random_search(
    estimator,
    X,
    y,
    *,
    param_distributions: dict,
    n_iter: int,
    scoring: str,
    cv,
    random_state=None,
    n_jobs=None,
    blas_threads: int | None = 1,
    refit=True,
    stage_name: str = "Random search",
    stage_recorder=None,
    distance_cache,
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
    pytorch_candidate_batch_size: int = 1,
    allow_no_winner=False,
) -> CachedRandomSearchCV:
    if not param_distributions:
        raise ValueError("param_distributions must contain at least one parameter.")

    search = CachedRandomSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        blas_threads=blas_threads,
        refit=refit,
        distance_cache=distance_cache,
        cached_scoring_backend=cached_scoring_backend,
        pytorch_device=pytorch_device,
        pytorch_devices=pytorch_devices,
        pytorch_candidate_batch_size=pytorch_candidate_batch_size,
        stage_recorder=stage_recorder, allow_no_winner=allow_no_winner,
    )
    search.stage_name = stage_name
    search.fit(X, y)
    attach_random_search_history(search, scoring=scoring)
    search.distance_cache = None
    return search


def _maybe_build_nystrom_distance_cache(
    estimator,
    X,
    y,
    cv,
    *,
    n_components: int,
    block_size: int,
    dtype: np.dtype | type | str,
    n_jobs: int | None,
    memory_fraction: float,
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
):
    regressor = extract_regressor(estimator)
    names = resolve_sequence("names", regressor.names, n_components, "desc")
    kernel_types = resolve_sequence(
        "kernel_types", regressor.kernel_types, n_components, "rbf"
    )
    normalizations = resolve_sequence(
        "normalizations", regressor.normalizations, n_components, "none"
    )
    pca_components = resolve_sequence(
        "pca_components",
        getattr(regressor, "pca_components", None),
        n_components,
        None,
    )
    pca_whiten = resolve_sequence(
        "pca_whiten",
        getattr(regressor, "pca_whiten", False),
        n_components,
        False,
    )
    target_transformer = extract_target_transformer(estimator)
    distance_backend = normalize_cached_scoring_backend(cached_scoring_backend)

    try:
        return build_nystrom_distance_cache(
            X,
            y,
            cv,
            names=names,
            kernel_products=getattr(regressor, "kernel_products", None),
            kernel_types=kernel_types,
            normalizations=normalizations,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            target_transformer=target_transformer,
            n_landmarks=regressor.n_landmarks,
            landmark_selection=regressor.landmark_selection,
            batch_size=regressor.batch_size,
            eigenvalue_floor=regressor.eigenvalue_floor,
            random_state=regressor.random_state,
            block_size=block_size,
            dtype=np.dtype(dtype),
            n_jobs=n_jobs,
            memory_fraction=memory_fraction,
            distance_backend=distance_backend,
            pytorch_device=pytorch_device,
            pytorch_devices=pytorch_devices,
        )
    except UnsupportedDistanceKernelError as exc:
        logger.info(f"Nyström distance cache disabled: {exc}")
        return None


def _maybe_build_distance_cache(
    estimator,
    X,
    y,
    cv,
    *,
    exclude_constant_blocks=False,
    n_components: int,
    block_size: int,
    dtype: np.dtype | type | str,
    n_jobs: int | None,
    memory_fraction: float,
    storage: str = "device",
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
):
    regressor = extract_regressor(estimator)
    names = resolve_sequence("names", regressor.names, n_components, "desc")
    kernel_types = resolve_sequence(
        "kernel_types", regressor.kernel_types, n_components, "rbf"
    )
    normalizations = resolve_sequence(
        "normalizations", regressor.normalizations, n_components, "none"
    )
    pca_components = resolve_sequence(
        "pca_components",
        getattr(regressor, "pca_components", None),
        n_components,
        None,
    )
    pca_whiten = resolve_sequence(
        "pca_whiten",
        getattr(regressor, "pca_whiten", False),
        n_components,
        False,
    )
    target_transformer = extract_target_transformer(estimator)
    distance_backend = normalize_cached_scoring_backend(cached_scoring_backend)

    try:
        return build_distance_cache(
            X,
            y,
            cv,
            names=names,
            linear_baseline=getattr(regressor, "linear_baseline", None),
            target_readout=getattr(estimator, "readout", None),
            exclude_constant_blocks=exclude_constant_blocks,
            kernel_products=getattr(regressor, "kernel_products", None),
            kernel_types=kernel_types,
            normalizations=normalizations,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            target_transformer=target_transformer,
            block_size=block_size,
            dtype=np.dtype(dtype),
            n_jobs=n_jobs,
            memory_fraction=memory_fraction,
            distance_backend=distance_backend,
            storage=storage,
            pytorch_device=pytorch_device,
            pytorch_devices=pytorch_devices,
        )
    except UnsupportedDistanceKernelError as exc:
        logger.info(f"Distance cache disabled: {exc}")
        return None


def _prepare_scoring_distance_cache(
    distance_cache,
    *,
    cached_scoring_backend: str,
    pytorch_device: str | None,
    pytorch_devices,
    dtype,
):
    if distance_cache is None:
        return None
    if is_nystrom_distance_cache(distance_cache):
        if normalize_cached_scoring_backend(cached_scoring_backend) == "numpy":
            return distance_cache
        if distance_cache.backend == "pytorch":
            return distance_cache
        logger.info(
            "Transferring Nyström distance cache to PyTorch device %s.",
            pytorch_device,
        )
        return nystrom_cache_to_pytorch(
            distance_cache,
            device=pytorch_device,
            devices=pytorch_devices,
            dtype=dtype,
        )

    if normalize_cached_scoring_backend(cached_scoring_backend) == "numpy":
        return distance_cache

    from composite_krr.backends.torch_cache import TorchDistanceCache, distance_cache_to_pytorch

    if isinstance(distance_cache, TorchDistanceCache):
        return distance_cache

    logger.debug(
        "Transferring distance cache to PyTorch device %s for cached scoring.",
        pytorch_device,
    )
    return distance_cache_to_pytorch(
        distance_cache,
        device=pytorch_device,
        devices=pytorch_devices,
        dtype=dtype,
    )


def _cache_distance_dtype(cache):
    distance = cache.folds[0].train_distances[0]
    dtype = getattr(distance, "dtype", None)
    if dtype is not None:
        return dtype
    return np.asarray(distance).dtype


def _clone_with_params(estimator, *, prefix: str, **params):
    fixed_params = {
        f"{prefix}{name}": value
        for name, value in params.items()
        if value is not None
    }
    cloned = clone(estimator)
    if fixed_params:
        cloned.set_params(**fixed_params)
    return cloned


def _best_search_stage(stages):
    if not stages:
        raise ValueError("At least one search stage is required.")

    finite_stages = [
        stage
        for stage in stages
        if np.isfinite(float(getattr(stage, "best_score_", -np.inf)))
    ]
    if not finite_stages:
        raise ValueError("No search stage has a finite best CV score.")

    return max(finite_stages, key=lambda stage: float(stage.best_score_))


def _complete_prefixed_params_from_estimator(
    estimator,
    *,
    prefix: str,
    n_components: int,
) -> dict:
    params = _complete_unprefixed_params_from_estimator(
        estimator,
        n_components=n_components,
    )
    return {f"{prefix}{name}": value for name, value in params.items()}


def _complete_prefixed_params_from_search(
    search,
    *,
    prefix: str,
    n_components: int,
) -> dict:
    params = _complete_unprefixed_params_from_search(
        search,
        n_components=n_components,
    )
    return {f"{prefix}{name}": value for name, value in params.items()}


def _complete_unprefixed_params_from_search(search, *, n_components: int) -> dict:
    best_estimator = getattr(search, "best_estimator_", None)
    if best_estimator is not None:
        return _complete_unprefixed_params_from_estimator(
            best_estimator,
            n_components=n_components,
        )

    if not hasattr(search, "estimator") or not hasattr(search, "best_params_"):
        raise AttributeError(
            "Search stage must expose either `best_estimator_` or both "
            "`estimator` and `best_params_`."
        )

    candidate = clone(search.estimator)
    if search.best_params_:
        candidate.set_params(**search.best_params_)
    return _complete_unprefixed_params_from_estimator(
        candidate,
        n_components=n_components,
    )


def _fit_final_estimator_from_stage(
    selected_stage,
    estimator,
    X,
    y,
    *,
    final_params: dict,
):
    best_estimator = getattr(selected_stage, "best_estimator_", None)
    if best_estimator is not None:
        return best_estimator

    final_estimator = clone(estimator)
    final_estimator.set_params(**final_params)
    final_estimator.fit(X, y)
    return final_estimator


def _release_cached_scoring_memory(*, cached_scoring_backend: str, stage_clock=perf_counter) -> list[tuple[float, float, str]]:
    time_log.debug("Collecting Python garbage before refit.")
    start = stage_clock()
    gc.collect()
    timings = [(start, stage_clock(), "Training: Python Garbage Collection")]
    if normalize_cached_scoring_backend(cached_scoring_backend) != "pytorch":
        return timings

    try:
        from composite_krr.backends.torch_runtime import require_torch

        torch = require_torch()
    except ImportError:
        return timings

    if torch.cuda.is_available():
        time_log.debug("Trimming the PyTorch CUDA allocator before refit.")
        start = stage_clock()
        for device_index in range(torch.cuda.device_count()):
            with torch.cuda.device(device_index):
                torch.cuda.empty_cache()
        timings.append((start, stage_clock(), "Training: CUDA Allocator Trim"))
    return timings


def _complete_unprefixed_params_from_estimator(estimator, *, n_components: int) -> dict:
    regressor = extract_regressor(estimator)
    alpha, gammas, weights = resolve_kernel_hyperparameters(
        regressor,
        n_components=n_components,
    )
    return {
        "alpha": float(alpha),
        "gammas": [float(value) for value in np.asarray(gammas, dtype=float)],
        "kernel_weights": [
            float(value)
            for value in np.asarray(weights, dtype=float)
        ],
    }
