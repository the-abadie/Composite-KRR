from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.typing import NDArray

from composite_krr.backends.torch_cache import (
    TorchDistanceCache,
    TorchFoldDistanceCache,
    _ensure_torch_fold,
    _torch_cache_device_count,
    _torch_cache_has_multiple_devices,
    _warm_up_torch_cache_devices,
    distance_cache_to_pytorch,
)
from composite_krr.backends.torch_prediction import (
    _predict_batch_from_torch_fold,
)
from composite_krr.backends.torch_runtime import (
    require_torch,
)
from composite_krr.backends.torch_transforms import (
    _inverse_transform_prediction_batch,
    _inverse_transform_prediction_batch_pytorch,
)
from composite_krr.cv.folds import DistanceCache, FoldDistanceCache
from composite_krr.cv.targets import score_predictions
from composite_krr.data.target_arrays import as_target_matrix
from composite_krr.estimators.inputs import (
    validate_candidate_arrays as _validate_candidate_arrays,
)


def predict_fold_from_distances_pytorch(
    fold: FoldDistanceCache | TorchFoldDistanceCache,
    *,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
    device: str | None = "auto",
    dtype=None,
) -> NDArray:
    torch_fold = _ensure_torch_fold(fold, device=device, dtype=dtype)
    y_pred_batch = _predict_batch_from_torch_fold(
        torch_fold,
        alphas=np.asarray([alpha], dtype=float),
        gammas=np.asarray([gammas], dtype=float),
        weights=np.asarray([weights], dtype=float),
        kernel_types=kernel_types,
        kernel_products=kernel_products,
    )
    return _inverse_transform_prediction_batch(torch_fold, y_pred_batch)[0]


def score_fold_from_distances_pytorch(
    fold: FoldDistanceCache | TorchFoldDistanceCache,
    *,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    scoring,
    kernel_types: list[str],
    kernel_products=(),
    device: str | None = "auto",
    dtype=None,
) -> float:
    y_pred = predict_fold_from_distances_pytorch(
        fold,
        alpha=alpha,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        device=device,
        dtype=dtype,
    )
    y_validation = (
        fold.y_validation
        if isinstance(fold, FoldDistanceCache)
        else fold.y_validation
    )
    return score_predictions(y_validation, y_pred, scoring, target_transformer=fold.target_transformer)


def score_candidates_from_cache_pytorch(
    *,
    alphas,
    gammas,
    weights,
    cache: DistanceCache | TorchDistanceCache,
    scoring,
    device: str | None = "auto",
    devices=None,
    dtype=None,
    candidate_batch_size: int = 1,
) -> NDArray:
    torch_cache = (
        cache
        if isinstance(cache, TorchDistanceCache)
        else distance_cache_to_pytorch(
            cache,
            device=device,
            devices=devices,
            dtype=dtype,
        )
    )
    torch = require_torch()
    alphas, gammas, weights = _validate_candidate_arrays(
        alphas,
        gammas,
        weights,
        n_components=torch_cache.n_components,
        n_terms=torch_cache.n_components + len(torch_cache.kernel_products),
    )
    if candidate_batch_size <= 0:
        raise ValueError("candidate_batch_size must be a positive int.")

    n_candidates = alphas.shape[0]
    split_scores = np.empty((n_candidates, len(torch_cache.folds)), dtype=float)
    if _torch_cache_has_multiple_devices(torch_cache):
        _warm_up_torch_cache_devices(torch_cache)
        with ThreadPoolExecutor(
            max_workers=_torch_cache_device_count(torch_cache)
        ) as executor:
            futures = [
                executor.submit(
                    _score_all_candidates_for_fold,
                    fold_index,
                    fold,
                    alphas,
                    gammas,
                    weights,
                    torch_cache.kernel_types,
                    scoring,
                    candidate_batch_size,
                    torch_cache.kernel_products,
                )
                for fold_index, fold in enumerate(torch_cache.folds)
            ]
            for future in futures:
                fold_index, fold_scores = future.result()
                split_scores[:, fold_index] = fold_scores
    else:
        with torch.no_grad():
            for fold_index, fold in enumerate(torch_cache.folds):
                fold_scores = _score_all_candidates_for_fold(
                    fold_index,
                    fold,
                    alphas,
                    gammas,
                    weights,
                    torch_cache.kernel_types,
                    scoring,
                    candidate_batch_size,
                    torch_cache.kernel_products,
                )[1]
                split_scores[:, fold_index] = fold_scores

    return split_scores


def _score_all_candidates_for_fold(
    fold_index: int,
    fold: TorchFoldDistanceCache,
    alphas: NDArray,
    gammas: NDArray,
    weights: NDArray,
    kernel_types: list[str],
    scoring,
    candidate_batch_size: int,
    kernel_products=(),
) -> tuple[int, NDArray]:
    torch = require_torch()
    device = fold.y_train_transformed.device
    if getattr(device, "type", None) == "cuda":
        torch.cuda.set_device(device)

    n_candidates = alphas.shape[0]
    fold_scores = np.empty(n_candidates, dtype=float)
    with torch.no_grad():
        for start in range(0, n_candidates, candidate_batch_size):
            stop = min(start + candidate_batch_size, n_candidates)
            fold_scores[start:stop] = _score_candidate_batch_for_fold(
                fold,
                alphas=alphas[start:stop],
                gammas=gammas[start:stop],
                weights=weights[start:stop],
                kernel_types=kernel_types,
                kernel_products=kernel_products,
                scoring=scoring,
            )

    return fold_index, fold_scores


def _score_candidate_batch_for_fold(
    fold: TorchFoldDistanceCache,
    *,
    alphas: NDArray,
    gammas: NDArray,
    weights: NDArray,
    kernel_types: list[str],
    kernel_products=(),
    scoring,
) -> NDArray:
    try:
        y_pred_batch = _predict_batch_from_torch_fold(
            fold,
            alphas=alphas,
            gammas=gammas,
            weights=weights,
            kernel_types=kernel_types,
            kernel_products=kernel_products,
        )
    except RuntimeError as exc:
        if not _is_torch_linalg_error(exc):
            raise
        if len(alphas) == 1:
            return np.asarray([np.nan], dtype=float)

        scores = [
            _score_candidate_batch_for_fold(
                fold,
                alphas=alphas[index : index + 1],
                gammas=gammas[index : index + 1],
                weights=weights[index : index + 1],
                kernel_types=kernel_types,
                kernel_products=kernel_products,
                scoring=scoring,
            )[0]
            for index in range(len(alphas))
        ]
        return np.asarray(scores, dtype=float)

    torch_scores = _score_prediction_batch_pytorch(fold, y_pred_batch, scoring)
    if torch_scores is not None:
        return torch_scores.detach().cpu().numpy().astype(float, copy=False)

    y_pred_batch_np = _inverse_transform_prediction_batch(fold, y_pred_batch)
    return np.asarray(
        [
            score_predictions(fold.y_validation, y_pred, scoring, target_transformer=fold.target_transformer)
            for y_pred in y_pred_batch_np
        ],
        dtype=float,
    )


def _score_prediction_batch_pytorch(
    fold: TorchFoldDistanceCache,
    y_pred_batch,
    scoring,
):
    from composite_krr.cv.target_scoring import TransformedTargetScorer
    transformed = isinstance(scoring, TransformedTargetScorer)
    if not isinstance(scoring, str) and not transformed:
        return None

    torch = require_torch()
    if transformed:
        name = scoring.name
        y_pred = y_pred_batch
        if fold.baseline_validation is not None:
            y_pred = y_pred + fold.baseline_validation
        if fold.target_transformer is None:
            raise ValueError("Transformed target scoring requires a fold-fitted target transformer.")
        transformed_true = fold.target_transformer.transform(as_target_matrix(fold.y_validation, dtype=float))
        y_true = torch.as_tensor(transformed_true, dtype=y_pred.dtype, device=y_pred.device)
    else:
        name = scoring
        y_pred = _inverse_transform_prediction_batch_pytorch(fold, y_pred_batch)
        if y_pred is None:
            return None
        y_true = fold.y_validation_torch
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    y_true = y_true.unsqueeze(0)
    diff = y_pred - y_true

    if name == "neg_mean_absolute_error":
        return -torch.mean(torch.abs(diff), dim=(1, 2))
    if name == "neg_mean_squared_error":
        return -torch.mean(diff * diff, dim=(1, 2))
    if name == "neg_root_mean_squared_error":
        per_target_mse = torch.mean(diff * diff, dim=1)
        return -torch.mean(torch.sqrt(per_target_mse), dim=1)
    if name == "r2":
        ss_res = torch.sum(diff * diff, dim=1)
        y_centered = y_true - torch.mean(y_true, dim=1, keepdim=True)
        ss_tot = torch.sum(y_centered * y_centered, dim=1)
        raw_scores = 1.0 - ss_res / ss_tot
        perfect_scores = torch.ones_like(raw_scores)
        imperfect_scores = torch.zeros_like(raw_scores)
        finite_constant_scores = torch.where(
            ss_res == 0.0,
            perfect_scores,
            imperfect_scores,
        )
        return torch.mean(
            torch.where(ss_tot == 0.0, finite_constant_scores, raw_scores),
            dim=1,
        )

    return None


def _is_torch_linalg_error(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return "linalg" in message or "singular" in message or "cholesky" in message
