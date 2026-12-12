"""Compatibility imports. New code uses composite_krr.cv."""

from composite_krr.cv.nystrom_cache import (
    build_nystrom_distance_cache as build_nystrom_distance_cache,
)
from composite_krr.cv.nystrom_folds import (
    NystromDistanceCache as NystromDistanceCache,
    NystromFoldDistanceCache as NystromFoldDistanceCache,
    _ComponentFoldNystromDistanceCache as _ComponentFoldNystromDistanceCache,
    _NystromFoldMetadata as _NystromFoldMetadata,
    assemble_nystrom_distance_caches as assemble_nystrom_distance_caches,
    build_component_fold_nystrom_distance_cache as build_component_fold_nystrom_distance_cache,
    build_nystrom_fold_metadata as build_nystrom_fold_metadata,
    estimate_nystrom_cache_nbytes as estimate_nystrom_cache_nbytes,
    is_nystrom_distance_cache as is_nystrom_distance_cache,
    is_nystrom_regressor as is_nystrom_regressor,
    validate_nystrom_cache_memory as validate_nystrom_cache_memory,
)
from composite_krr.cv.nystrom_torch import (
    _cache_has_multiple_torch_devices as _cache_has_multiple_torch_devices,
    _cache_torch_device_count as _cache_torch_device_count,
    _composite_kernel_from_distance_batch_pytorch as _composite_kernel_from_distance_batch_pytorch,
    _is_torch_linalg_error as _is_torch_linalg_error,
    _nystrom_fold_to_pytorch as _nystrom_fold_to_pytorch,
    _nystrom_normalizer_pytorch as _nystrom_normalizer_pytorch,
    _safe_score_fold_pytorch as _safe_score_fold_pytorch,
    _score_all_candidates_for_torch_fold as _score_all_candidates_for_torch_fold,
    _warm_up_torch_linalg as _warm_up_torch_linalg,
    _warm_up_torch_linalg_for_cache as _warm_up_torch_linalg_for_cache,
    nystrom_cache_to_pytorch as nystrom_cache_to_pytorch,
    predict_fold_from_nystrom_cache_pytorch as predict_fold_from_nystrom_cache_pytorch,
)
from composite_krr.cv.nystrom_scoring import (
    _composite_kernel_from_distance_batch_numpy as _composite_kernel_from_distance_batch_numpy,
    _nystrom_normalizer_numpy as _nystrom_normalizer_numpy,
    _safe_score_fold_numpy as _safe_score_fold_numpy,
    _score_candidate_fold_numpy as _score_candidate_fold_numpy,
    _threadpool_limits_for_blas as _threadpool_limits_for_blas,
    _validate_candidate_arrays as _validate_candidate_arrays,
    predict_fold_from_nystrom_cache_numpy as predict_fold_from_nystrom_cache_numpy,
    score_candidates_from_nystrom_cache as score_candidates_from_nystrom_cache,
    score_candidates_from_nystrom_cache_numpy as score_candidates_from_nystrom_cache_numpy,
    score_candidates_from_nystrom_cache_pytorch as score_candidates_from_nystrom_cache_pytorch,
)
from composite_krr.cv.nystrom_folds import (
    _batch_slices as _batch_slices,
)
from composite_krr.kernels.functions import (
    UnsupportedDistanceKernelError as UnsupportedDistanceKernelError,
)
