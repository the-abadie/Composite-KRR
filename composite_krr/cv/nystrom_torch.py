"""Transfer Nyström folds to Torch and predict in device batches."""
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from composite_krr.cv.nystrom_folds import (
    NystromDistanceCache,
    NystromFoldDistanceCache,
    _batch_slices,
)
from composite_krr.cv.targets import inverse_transform_target, score_predictions
from composite_krr.data.target_arrays import as_target_matrix
from composite_krr.kernels.task import solve_task_kernel

_TORCH_LINALG_WARMUP_LOCK = Lock()


_TORCH_LINALG_WARMED: set[tuple[str, str]] = set()


def nystrom_cache_to_pytorch(
    cache: NystromDistanceCache,
    *,
    device: str | None = "auto",
    devices=None,
    dtype=None,
) -> NystromDistanceCache:
    from composite_krr.backends.torch_runtime import (
        require_torch,
        resolve_torch_devices,
        resolve_torch_dtype,
    )

    torch = require_torch()
    resolved_devices = resolve_torch_devices(
        torch,
        devices,
        fallback_device=device,
        max_devices=len(cache.folds),
    )
    sample_distance = cache.folds[0].train_landmark_distances[0]
    sample_dtype = getattr(sample_distance, "dtype", None)
    resolved_dtype = resolve_torch_dtype(torch, sample_dtype if dtype is None else dtype)

    folds = [
        _nystrom_fold_to_pytorch(
            fold,
            torch=torch,
            device=resolved_devices[fold_index % len(resolved_devices)],
            dtype=resolved_dtype,
        )
        for fold_index, fold in enumerate(cache.folds)
    ]
    return NystromDistanceCache(
        folds=folds,
        names=list(cache.names),
        kernel_products=cache.kernel_products,
        task_coupling=cache.task_coupling,
        kernel_types=list(cache.kernel_types),
        normalizations=list(cache.normalizations),
        pca_components=list(cache.pca_components),
        pca_whiten=list(cache.pca_whiten),
        n_landmarks=cache.n_landmarks,
        landmark_selection=cache.landmark_selection,
        batch_size=cache.batch_size,
        eigenvalue_floor=cache.eigenvalue_floor,
        backend="pytorch",
        estimated_nbytes=cache.estimated_nbytes,
        available_memory_nbytes=cache.available_memory_nbytes,
        memory_budget_nbytes=cache.memory_budget_nbytes,
        n_jobs=cache.n_jobs,
    )


def _nystrom_fold_to_pytorch(fold, *, torch, device, dtype):
    from composite_krr.backends.torch_runtime import as_torch_tensor

    y_validation = as_target_matrix(fold.y_validation, dtype=float)
    return NystromFoldDistanceCache(
        fold_id=fold.fold_id,
        train_indices=fold.train_indices,
        validation_indices=fold.validation_indices,
        landmark_local_indices=fold.landmark_local_indices,
        train_landmark_distances=[
            as_torch_tensor(distance, torch=torch, device=device, dtype=dtype)
            for distance in fold.train_landmark_distances
        ],
        validation_landmark_distances=[
            as_torch_tensor(distance, torch=torch, device=device, dtype=dtype)
            for distance in fold.validation_landmark_distances
        ],
        landmark_distances=[
            as_torch_tensor(distance, torch=torch, device=device, dtype=dtype)
            for distance in fold.landmark_distances
        ],
        y_train_transformed=as_torch_tensor(
            fold.y_train_transformed,
            torch=torch,
            device=device,
            dtype=dtype,
        ),
        y_validation=y_validation,
        target_transformer=fold.target_transformer,
        task_kernel=fold.task_kernel,
        batch_size=fold.batch_size,
        eigenvalue_floor=fold.eigenvalue_floor,
    )


def _score_all_candidates_for_torch_fold(
    fold_index: int,
    fold,
    alphas: NDArray,
    gammas: NDArray,
    weights: NDArray,
    kernel_types: list[str],
    scoring,
    kernel_products=(),
) -> tuple[int, NDArray]:
    scores = np.empty(alphas.shape[0], dtype=float)
    for candidate_index in range(alphas.shape[0]):
        scores[candidate_index] = _safe_score_fold_pytorch(
            fold,
            alpha=float(alphas[candidate_index]),
            gammas=gammas[candidate_index].tolist(),
            weights=weights[candidate_index].tolist(),
            kernel_types=kernel_types,
            kernel_products=kernel_products,
            scoring=scoring,
        )
    return fold_index, scores


def _safe_score_fold_pytorch(
    fold,
    *,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
    scoring,
) -> float:
    try:
        y_pred = predict_fold_from_nystrom_cache_pytorch(
            fold,
            alpha=alpha,
            gammas=gammas,
            weights=weights,
            kernel_types=kernel_types,
            kernel_products=kernel_products,
        )
        return score_predictions(fold.y_validation, y_pred, scoring, target_transformer=fold.target_transformer)
    except RuntimeError as exc:
        if _is_torch_linalg_error(exc):
            return np.nan
        raise


def predict_fold_from_nystrom_cache_pytorch(
    fold,
    *,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
) -> NDArray:
    from composite_krr.backends.torch_runtime import require_torch

    torch = require_torch()
    device = fold.y_train_transformed.device
    if getattr(device, "type", None) == "cuda":
        torch.cuda.set_device(device)

    with torch.no_grad():
        normalizer = _nystrom_normalizer_pytorch(
            fold.landmark_distances,
            gammas=gammas,
            weights=weights,
            kernel_types=kernel_types,
            kernel_products=kernel_products,
            eigenvalue_floor=fold.eigenvalue_floor,
        )
        rank = int(normalizer.shape[1])
        y_train = fold.y_train_transformed
        if y_train.ndim == 1:
            y_train = y_train.reshape(-1, 1)
        A = torch.eye(rank, dtype=normalizer.dtype, device=device) * (alpha if fold.task_kernel is None else 0.)
        B = torch.zeros((rank, y_train.shape[1]), dtype=normalizer.dtype, device=device)

        for start, stop in _batch_slices(y_train.shape[0], fold.batch_size):
            C = _composite_kernel_from_distance_batch_pytorch(
                fold.train_landmark_distances,
                gammas=gammas,
                weights=weights,
                kernel_types=kernel_types,
                kernel_products=kernel_products,
                row_slice=slice(start, stop),
            )
            Phi = C @ normalizer
            A += Phi.T @ Phi
            B += Phi.T @ y_train[start:stop]

        beta = torch.linalg.solve(A, B) if fold.task_kernel is None else solve_task_kernel(A, B, alpha, fold.task_kernel)
        n_validation = len(fold.validation_indices)
        y_pred = np.empty((n_validation, y_train.shape[1]), dtype=float)
        for start, stop in _batch_slices(n_validation, fold.batch_size):
            C = _composite_kernel_from_distance_batch_pytorch(
                fold.validation_landmark_distances,
                gammas=gammas,
                weights=weights,
                kernel_types=kernel_types,
                kernel_products=kernel_products,
                row_slice=slice(start, stop),
            )
            pred = (C @ normalizer) @ beta
            y_pred[start:stop] = pred.detach().cpu().numpy()

    return inverse_transform_target(fold.target_transformer, y_pred)


def _nystrom_normalizer_pytorch(
    landmark_distances,
    *,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
    eigenvalue_floor: float,
):
    from composite_krr.backends.torch_runtime import require_torch

    torch = require_torch()
    W = _composite_kernel_from_distance_batch_pytorch(
        landmark_distances,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        row_slice=None,
    )
    _warm_up_torch_linalg(W.device, W.dtype)
    W = 0.5 * (W + W.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(W)
    positive = eigenvalues[eigenvalues > 0]
    if positive.numel() == 0:
        raise RuntimeError("Nyström landmark kernel has no positive modes.")
    threshold = torch.max(positive) * float(eigenvalue_floor)
    keep = eigenvalues > threshold
    if not bool(torch.any(keep).item()):
        raise RuntimeError("Nyström landmark kernel has no retained modes.")
    eigenvalues = eigenvalues[keep]
    eigenvectors = eigenvectors[:, keep]
    return eigenvectors / torch.sqrt(eigenvalues).reshape(1, -1)


def _composite_kernel_from_distance_batch_pytorch(
    distances,
    *,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
    row_slice: slice | None,
):
    from composite_krr.backends.torch_prediction import (
        composite_kernel_from_distances_pytorch,
    )

    return composite_kernel_from_distances_pytorch(
        [distance if row_slice is None else distance[row_slice] for distance in distances],
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
    )


def _warm_up_torch_linalg_for_cache(cache: NystromDistanceCache) -> None:
    for fold in cache.folds:
        _warm_up_torch_linalg(
            fold.y_train_transformed.device,
            fold.y_train_transformed.dtype,
        )


def _warm_up_torch_linalg(device, dtype) -> None:
    from composite_krr.backends.torch_runtime import require_torch

    torch = require_torch()
    torch_device = torch.device(device)
    key = (str(torch_device), str(dtype))
    if key in _TORCH_LINALG_WARMED:
        return

    with _TORCH_LINALG_WARMUP_LOCK:
        if key in _TORCH_LINALG_WARMED:
            return
        if torch_device.type == "cuda":
            torch.cuda.set_device(torch_device)
        with torch.no_grad():
            eye = torch.eye(2, dtype=dtype, device=torch_device)
            symmetric = eye.clone()
            torch.linalg.eigh(symmetric)
            torch.linalg.solve(symmetric + 0.125 * eye, eye)
            if torch_device.type == "cuda":
                torch.cuda.synchronize(torch_device)
        _TORCH_LINALG_WARMED.add(key)


def _cache_has_multiple_torch_devices(cache: NystromDistanceCache) -> bool:
    return _cache_torch_device_count(cache) > 1


def _cache_torch_device_count(cache: NystromDistanceCache) -> int:
    return len(
        {
            str(fold.y_train_transformed.device)
            for fold in cache.folds
        }
    )


def _is_torch_linalg_error(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return "linalg" in message or "singular" in message or "cholesky" in message
