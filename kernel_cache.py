"""Compatibility imports. New code uses composite_krr.cv."""

from composite_krr.cv.cache import (
    _constant_block as _constant_block,
    build_distance_cache as build_distance_cache,
)
from composite_krr.cv.resources import (
    _available_memory_from_proc_meminfo as _available_memory_from_proc_meminfo,
    _available_memory_from_psutil as _available_memory_from_psutil,
    _available_memory_from_sysconf as _available_memory_from_sysconf,
    _available_memory_from_vm_stat as _available_memory_from_vm_stat,
    array_nbytes as array_nbytes,
    available_memory_bytes as available_memory_bytes,
    estimate_distance_cache_nbytes as estimate_distance_cache_nbytes,
    format_nbytes as format_nbytes,
    normalize_distance_backend as normalize_distance_backend,
    pytorch_device_for_fold as pytorch_device_for_fold,
    resolve_cache_n_jobs as resolve_cache_n_jobs,
    resolve_cache_pytorch_devices as resolve_cache_pytorch_devices,
    validate_distance_cache_memory as validate_distance_cache_memory,
)
from composite_krr.cv.folds import (
    DistanceCache as DistanceCache,
    FoldDistanceCache as FoldDistanceCache,
    _ComponentFoldDistanceCache as _ComponentFoldDistanceCache,
    _FoldDistanceMetadata as _FoldDistanceMetadata,
    assemble_fold_distance_caches as assemble_fold_distance_caches,
    build_component_fold_distance_cache as build_component_fold_distance_cache,
    build_fold_distance_cache as build_fold_distance_cache,
    build_fold_distance_metadata as build_fold_distance_metadata,
)
from composite_krr.cv.prediction import (
    composite_kernel_from_distances as composite_kernel_from_distances,
    composite_kernel_from_distances_pytorch as composite_kernel_from_distances_pytorch,
    predict_fold_from_distances as predict_fold_from_distances,
    predict_fold_from_distances_pytorch as predict_fold_from_distances_pytorch,
    score_fold_from_distances as score_fold_from_distances,
    score_fold_from_distances_pytorch as score_fold_from_distances_pytorch,
    thread_kernel_work_buffers as thread_kernel_work_buffers,
    work_buffer_for as work_buffer_for,
)
from composite_krr.cv.targets import (
    _PredictionOnlyRegressor as _PredictionOnlyRegressor,
    extract_regressor as extract_regressor,
    extract_target_transformer as extract_target_transformer,
    fit_target_transformer as fit_target_transformer,
    inverse_transform_target as inverse_transform_target,
    score_predictions as score_predictions,
)
from composite_krr.estimators.inputs import (
    resolve_kernel_hyperparameters as resolve_kernel_hyperparameters,
)
from composite_krr.kernels.functions import (
    KernelDistanceSpec as KernelDistanceSpec,
    UnsupportedDistanceKernelError as UnsupportedDistanceKernelError,
    pairwise_cross_lp_distance_pytorch as pairwise_cross_lp_distance_pytorch,
    pairwise_self_lp_distance_pytorch as pairwise_self_lp_distance_pytorch,
)
