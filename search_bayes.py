"""Compatibility imports. New code uses composite_krr.search."""

from composite_krr.search.bayesian import (
    BayesianSearchResult as BayesianSearchResult,
    _import_same_run_observations as _import_same_run_observations,
    _prepare_bayesian_distance_cache as _prepare_bayesian_distance_cache,
    _progress_milestones as _progress_milestones,
    _release_cached_scoring_memory as _release_cached_scoring_memory,
    fit_bayesian_search as fit_bayesian_search,
)
from composite_krr.search.bayesian_batches import (
    _batched_patience_stop_requested as _batched_patience_stop_requested,
    _log_batched_progress as _log_batched_progress,
    _mean_finite_scores as _mean_finite_scores,
    _optimize_bayesian_search_batched as _optimize_bayesian_search_batched,
    _score_bayesian_param_batch as _score_bayesian_param_batch,
)
from composite_krr.search.bayesian_trials import (
    _as_component_bounds as _as_component_bounds,
    _center_logits as _center_logits,
    _enqueue_initial_bayesian_trial as _enqueue_initial_bayesian_trial,
    _looks_like_single_bounds as _looks_like_single_bounds,
    _params_from_bayesian_trial as _params_from_bayesian_trial,
    _prefix_params as _prefix_params,
    _softmax as _softmax,
    _suggest_bayesian_params as _suggest_bayesian_params,
    _unprefix_params as _unprefix_params,
    _validate_log_bounds as _validate_log_bounds,
)
from composite_krr.search.parameters import (
    _clone_with_params as _clone_with_params,
)
from composite_krr.search.cache import (
    _cache_distance_dtype as _cache_distance_dtype,
)
from composite_krr.search.sampling import (
    _normalize_weights as _normalize_weights,
    _validate_kernel_weight_bounds as _validate_kernel_weight_bounds,
)
