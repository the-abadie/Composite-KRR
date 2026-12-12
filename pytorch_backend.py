"""Compatibility imports. New code uses composite_krr.backends."""

from composite_krr.backends.torch_scoring import (
    _is_torch_linalg_error as _is_torch_linalg_error,
    _score_all_candidates_for_fold as _score_all_candidates_for_fold,
    _score_candidate_batch_for_fold as _score_candidate_batch_for_fold,
    _score_prediction_batch_pytorch as _score_prediction_batch_pytorch,
    _validate_candidate_arrays as _validate_candidate_arrays,
    predict_fold_from_distances_pytorch as predict_fold_from_distances_pytorch,
    score_candidates_from_cache_pytorch as score_candidates_from_cache_pytorch,
    score_fold_from_distances_pytorch as score_fold_from_distances_pytorch,
)
from composite_krr.backends.torch_cache import (
    TorchDistanceCache as TorchDistanceCache,
    TorchFoldDistanceCache as TorchFoldDistanceCache,
    _ensure_torch_fold as _ensure_torch_fold,
    _fold_distance_cache_to_pytorch as _fold_distance_cache_to_pytorch,
    _torch_cache_device_count as _torch_cache_device_count,
    _torch_cache_devices as _torch_cache_devices,
    _torch_cache_has_multiple_devices as _torch_cache_has_multiple_devices,
    _warm_up_torch_cache_devices as _warm_up_torch_cache_devices,
    distance_cache_to_pytorch as distance_cache_to_pytorch,
)
from composite_krr.backends.torch_prediction import (
    _additive_kernel as _additive_kernel,
    _cholesky_solve_spd_batch as _cholesky_solve_spd_batch,
    _is_cuda_invalid_argument_error as _is_cuda_invalid_argument_error,
    _predict_batch_from_torch_fold as _predict_batch_from_torch_fold,
    composite_kernel_from_distances_pytorch as composite_kernel_from_distances_pytorch,
)
from composite_krr.backends.torch_transforms import (
    _inverse_function_transformer_pytorch as _inverse_function_transformer_pytorch,
    _inverse_power_transformer_pytorch as _inverse_power_transformer_pytorch,
    _inverse_standard_scaler_pytorch as _inverse_standard_scaler_pytorch,
    _inverse_transform_prediction_batch as _inverse_transform_prediction_batch,
    _inverse_transform_prediction_batch_pytorch as _inverse_transform_prediction_batch_pytorch,
    _inverse_transform_tensor_pytorch as _inverse_transform_tensor_pytorch,
)
from composite_krr.backends.torch_distances import (
    pairwise_cross_lp_distance_pytorch as pairwise_cross_lp_distance_pytorch,
    pairwise_self_lp_distance_pytorch as pairwise_self_lp_distance_pytorch,
)
from composite_krr.backends.torch_runtime import (
    as_torch_tensor as as_torch_tensor,
    require_torch as require_torch,
    resolve_torch_device as resolve_torch_device,
    resolve_torch_devices as resolve_torch_devices,
    resolve_torch_dtype as resolve_torch_dtype,
)
from composite_krr.kernels.functions import (
    radial_torch as radial_torch,
)
