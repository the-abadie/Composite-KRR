"""Compatibility imports. New code uses composite_krr.search."""

from composite_krr.search.orchestration import (
    _validate_search_budget as _validate_search_budget,
    staged_random_search_cv as staged_random_search_cv,
)
from composite_krr.search.sampling import (
    LogUniformListBounds as LogUniformListBounds,
    SimplexWeightDistribution as SimplexWeightDistribution,
    _average_kernel_weights as _average_kernel_weights,
    _normalize_weights as _normalize_weights,
    _top_candidate_params as _top_candidate_params,
    _top_k_log_bounds as _top_k_log_bounds,
    _uniform_weights as _uniform_weights,
    _validate_kernel_weight_bounds as _validate_kernel_weight_bounds,
    make_param_distributions as make_param_distributions,
)
from composite_krr.search.parameters import (
    _branch_seed as _branch_seed,
    _clone_with_params as _clone_with_params,
    _complete_prefixed_params_from_estimator as _complete_prefixed_params_from_estimator,
    _complete_prefixed_params_from_search as _complete_prefixed_params_from_search,
    _complete_unprefixed_params_from_estimator as _complete_unprefixed_params_from_estimator,
    _complete_unprefixed_params_from_search as _complete_unprefixed_params_from_search,
)
from composite_krr.search.cache import (
    _cache_distance_dtype as _cache_distance_dtype,
    _maybe_build_distance_cache as _maybe_build_distance_cache,
    _maybe_build_nystrom_distance_cache as _maybe_build_nystrom_distance_cache,
    _prepare_scoring_distance_cache as _prepare_scoring_distance_cache,
    _prepare_search_cache as _prepare_search_cache,
    _release_cached_scoring_memory as _release_cached_scoring_memory,
)
from composite_krr.search.random import (
    CachedRandomSearchCV as CachedRandomSearchCV,
    _fit_cached_random_search as _fit_cached_random_search,
    _fit_random_search as _fit_random_search,
    _fit_search as _fit_search,
    _fit_search_impl as _fit_search_impl,
)
from composite_krr.search.stages import (
    _fit_bayesian_rounds as _fit_bayesian_rounds,
    _fit_random_stages as _fit_random_stages,
    _random_stage_observations as _random_stage_observations,
)
from composite_krr.search.refit import (
    StagedRandomSearchResult as StagedRandomSearchResult,
    _best_search_stage as _best_search_stage,
    _finish_search as _finish_search,
    _fit_final_estimator_from_stage as _fit_final_estimator_from_stage,
)
from composite_krr.estimators import (
    CompositeKRREstimator as CompositeKRREstimator,
)
from composite_krr.kernels.bandwidth import (
    _as_component_bounds as _as_component_bounds,
    _gamma_center_from_distance_medians as _gamma_center_from_distance_medians,
    _gamma_centers_from_distance_cache as _gamma_centers_from_distance_cache,
    _gamma_centers_from_full_data as _gamma_centers_from_full_data,
    _geometric_midpoint as _geometric_midpoint,
    _is_torch_tensor as _is_torch_tensor,
    _looks_like_single_bounds as _looks_like_single_bounds,
    _narrow_log_bounds_around as _narrow_log_bounds_around,
    _positive_finite_median as _positive_finite_median,
    _positive_finite_median_torch as _positive_finite_median_torch,
    _validate_log_bounds as _validate_log_bounds,
    estimate_gamma_bounds as estimate_gamma_bounds,
)
from composite_krr.search.bayesian import (
    BayesianSearchResult as BayesianSearchResult,
    fit_bayesian_search as fit_bayesian_search,
)
