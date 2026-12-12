"""Score landmark candidates across folds on the host or device."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from composite_krr.cv.nystrom_folds import NystromDistanceCache, _batch_slices
from composite_krr.cv.nystrom_torch import (
    _cache_has_multiple_torch_devices,
    _cache_torch_device_count,
    _score_all_candidates_for_torch_fold,
    _warm_up_torch_linalg_for_cache,
    nystrom_cache_to_pytorch,
)
from composite_krr.cv.prediction import composite_kernel_from_distances
from composite_krr.cv.resources import normalize_distance_backend, resolve_cache_n_jobs
from composite_krr.cv.targets import inverse_transform_target, score_predictions
from composite_krr.data.target_arrays import as_target_matrix
from composite_krr.estimators.inputs import (
    validate_candidate_arrays as _validate_candidate_arrays,
)
from composite_krr.kernels.task import solve_task_kernel


def score_candidates_from_nystrom_cache(
    *,
    alphas,
    gammas,
    weights,
    cache: NystromDistanceCache,
    scoring,
    backend: str = "numpy",
    n_jobs: int | None = None,
    blas_threads: int | None = None,
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
    pytorch_dtype=None,
    pytorch_candidate_batch_size: int = 1,
) -> NDArray:
    backend = normalize_distance_backend(backend)
    if backend == "pytorch" or cache.backend == "pytorch":
        return score_candidates_from_nystrom_cache_pytorch(
            alphas=alphas,
            gammas=gammas,
            weights=weights,
            cache=cache,
            scoring=scoring,
            device=pytorch_device,
            devices=pytorch_devices,
            dtype=pytorch_dtype,
            candidate_batch_size=pytorch_candidate_batch_size,
        )
    return score_candidates_from_nystrom_cache_numpy(
        alphas=alphas,
        gammas=gammas,
        weights=weights,
        cache=cache,
        scoring=scoring,
        n_jobs=n_jobs,
        blas_threads=blas_threads,
    )


def score_candidates_from_nystrom_cache_numpy(
    *,
    alphas,
    gammas,
    weights,
    cache: NystromDistanceCache,
    scoring,
    n_jobs: int | None = None,
    blas_threads: int | None = None,
) -> NDArray:
    alphas, gammas, weights = _validate_candidate_arrays(
        alphas,
        gammas,
        weights,
        n_components=cache.n_components,
        n_terms=cache.n_components + len(cache.kernel_products),
    )
    n_candidates = alphas.shape[0]
    n_folds = len(cache.folds)
    split_scores = np.empty((n_candidates, n_folds), dtype=float)

    if n_candidates == 0:
        return split_scores

    if n_jobs in (None, 1) or n_folds == 1:
        for candidate_index in range(n_candidates):
            for fold_index, fold in enumerate(cache.folds):
                split_scores[candidate_index, fold_index] = _safe_score_fold_numpy(
                    fold,
                    alpha=float(alphas[candidate_index]),
                    gammas=gammas[candidate_index].tolist(),
                    weights=weights[candidate_index].tolist(),
                    kernel_types=cache.kernel_types,
                    kernel_products=cache.kernel_products,
                    scoring=scoring,
                )
        return split_scores

    score_n_jobs = resolve_cache_n_jobs(n_jobs, n_tasks=n_candidates * n_folds)
    with _threadpool_limits_for_blas(blas_threads):
        scored_folds = Parallel(n_jobs=score_n_jobs, prefer="threads")(
            delayed(_score_candidate_fold_numpy)(
                candidate_index,
                fold_index,
                fold,
                float(alphas[candidate_index]),
                gammas[candidate_index].tolist(),
                weights[candidate_index].tolist(),
                cache.kernel_types,
                scoring,
                cache.kernel_products,
            )
            for candidate_index in range(n_candidates)
            for fold_index, fold in enumerate(cache.folds)
        )

    for candidate_index, fold_index, score in scored_folds:
        split_scores[candidate_index, fold_index] = score
    return split_scores


def score_candidates_from_nystrom_cache_pytorch(
    *,
    alphas,
    gammas,
    weights,
    cache: NystromDistanceCache,
    scoring,
    device: str | None = "auto",
    devices=None,
    dtype=None,
    candidate_batch_size: int = 1,
) -> NDArray:
    del candidate_batch_size
    torch_cache = (
        cache
        if cache.backend == "pytorch"
        else nystrom_cache_to_pytorch(cache, device=device, devices=devices, dtype=dtype)
    )
    alphas, gammas, weights = _validate_candidate_arrays(
        alphas,
        gammas,
        weights,
        n_components=torch_cache.n_components,
        n_terms=torch_cache.n_components + len(torch_cache.kernel_products),
    )
    n_candidates = alphas.shape[0]
    split_scores = np.empty((n_candidates, len(torch_cache.folds)), dtype=float)

    _warm_up_torch_linalg_for_cache(torch_cache)

    if _cache_has_multiple_torch_devices(torch_cache):
        with ThreadPoolExecutor(max_workers=_cache_torch_device_count(torch_cache)) as executor:
            futures = [
                executor.submit(
                    _score_all_candidates_for_torch_fold,
                    fold_index,
                    fold,
                    alphas,
                    gammas,
                    weights,
                    torch_cache.kernel_types,
                    scoring,
                    torch_cache.kernel_products,
                )
                for fold_index, fold in enumerate(torch_cache.folds)
            ]
            for future in futures:
                fold_index, fold_scores = future.result()
                split_scores[:, fold_index] = fold_scores
    else:
        for fold_index, fold in enumerate(torch_cache.folds):
            split_scores[:, fold_index] = _score_all_candidates_for_torch_fold(
                fold_index,
                fold,
                alphas,
                gammas,
                weights,
                torch_cache.kernel_types,
                scoring,
                torch_cache.kernel_products,
            )[1]
    return split_scores


def _score_candidate_fold_numpy(
    candidate_index: int,
    fold_index: int,
    fold,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    scoring,
    kernel_products=(),
) -> tuple[int, int, float]:
    score = _safe_score_fold_numpy(
        fold,
        alpha=alpha,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        scoring=scoring,
    )
    return candidate_index, fold_index, score


def _safe_score_fold_numpy(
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
        y_pred = predict_fold_from_nystrom_cache_numpy(
            fold,
            alpha=alpha,
            gammas=gammas,
            weights=weights,
            kernel_types=kernel_types,
            kernel_products=kernel_products,
        )
        return score_predictions(fold.y_validation, y_pred, scoring, target_transformer=fold.target_transformer)
    except np.linalg.LinAlgError:
        return np.nan


def predict_fold_from_nystrom_cache_numpy(
    fold,
    *,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
) -> NDArray:
    normalizer = _nystrom_normalizer_numpy(
        fold.landmark_distances,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        eigenvalue_floor=fold.eigenvalue_floor,
    )
    rank = normalizer.shape[1]
    y_train = as_target_matrix(fold.y_train_transformed)
    A = np.eye(rank, dtype=normalizer.dtype) * (alpha if fold.task_kernel is None else 0.)
    B = np.zeros((rank, y_train.shape[1]), dtype=normalizer.dtype)

    for start, stop in _batch_slices(y_train.shape[0], fold.batch_size):
        C = _composite_kernel_from_distance_batch_numpy(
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

    beta = np.linalg.solve(A, B) if fold.task_kernel is None else solve_task_kernel(A, B, alpha, fold.task_kernel)
    n_validation = len(fold.validation_indices)
    y_pred = np.empty((n_validation, y_train.shape[1]), dtype=normalizer.dtype)
    for start, stop in _batch_slices(n_validation, fold.batch_size):
        C = _composite_kernel_from_distance_batch_numpy(
            fold.validation_landmark_distances,
            gammas=gammas,
            weights=weights,
            kernel_types=kernel_types,
            kernel_products=kernel_products,
            row_slice=slice(start, stop),
        )
        y_pred[start:stop] = (C @ normalizer) @ beta

    return inverse_transform_target(fold.target_transformer, y_pred)


def _nystrom_normalizer_numpy(
    landmark_distances: list[NDArray],
    *,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
    eigenvalue_floor: float,
) -> NDArray:
    W = _composite_kernel_from_distance_batch_numpy(
        landmark_distances,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        row_slice=None,
    )
    W = 0.5 * (W + W.T)
    eigenvalues, eigenvectors = np.linalg.eigh(W)
    positive = eigenvalues[eigenvalues > 0]
    if positive.size == 0:
        raise np.linalg.LinAlgError("Nyström landmark kernel has no positive modes.")
    threshold = max(float(np.max(positive)) * eigenvalue_floor, 0.0)
    keep = eigenvalues > threshold
    if not np.any(keep):
        raise np.linalg.LinAlgError("Nyström landmark kernel has no retained modes.")
    eigenvalues = eigenvalues[keep]
    eigenvectors = eigenvectors[:, keep]
    return eigenvectors / np.sqrt(eigenvalues)[None, :]


def _composite_kernel_from_distance_batch_numpy(
    distances: list[NDArray],
    *,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
    row_slice: slice | None,
) -> NDArray:
    return composite_kernel_from_distances(
        [distance if row_slice is None else distance[row_slice] for distance in distances],
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
    )


def _threadpool_limits_for_blas(blas_threads: int | None):
    if blas_threads is None:
        return nullcontext()
    return threadpool_limits(limits=blas_threads)
