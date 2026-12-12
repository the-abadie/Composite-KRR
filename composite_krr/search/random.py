"""Execute an individual random stage with cached or scikit-learn scoring."""
import logging
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV

from composite_krr.cv.scoring import (
    cache_with_task_coupling,
    candidate_task_coupling,
    normalize_cached_scoring_backend,
    resolve_candidate_hyperparameter_arrays,
    score_candidates_from_cache,
)
from composite_krr.reporting.history import (
    attach_random_search_history,
)
from composite_krr.search.evidence import describe_distribution

logger = logging.getLogger("search")

from composite_krr.search.cache import _cache_distance_dtype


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
