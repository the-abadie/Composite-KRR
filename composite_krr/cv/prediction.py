"""Assemble kernels and predict using cached exact fold distances."""
import threading

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

from composite_krr.cv.folds import FoldDistanceCache
from composite_krr.cv.targets import inverse_transform_target, score_predictions
from composite_krr.kernels.functions import (
    distance_spec_for_kernel,
    radial_numpy,
)
from composite_krr.kernels.mixing import mix_kernel_terms, validate_kernel_parameters
from composite_krr.kernels.task import solve_task_kernel

_kernel_work_buffers = threading.local()


def score_fold_from_distances(
    fold: FoldDistanceCache,
    *,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    scoring,
    kernel_types: list[str],
    kernel_products=(),
) -> float:
    y_pred = predict_fold_from_distances(
        fold,
        alpha=alpha,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
    )
    return score_predictions(fold.y_validation, y_pred, scoring, target_transformer=fold.target_transformer)


def score_fold_from_distances_pytorch(
    fold: FoldDistanceCache,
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
    from composite_krr.backends.torch_scoring import (
        score_fold_from_distances_pytorch as _impl,
    )

    return _impl(
        fold,
        alpha=alpha,
        gammas=gammas,
        weights=weights,
        scoring=scoring,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        device=device,
        dtype=dtype,
    )


def predict_fold_from_distances(
    fold: FoldDistanceCache,
    *,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
) -> NDArray:
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}.")

    work_buffers = thread_kernel_work_buffers()
    K_train = composite_kernel_from_distances(
        fold.train_distances,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        out=work_buffer_for(
            work_buffers,
            fold.train_distances[0].shape,
            fold.train_distances[0].dtype,
            "total",
        ),
        temp=work_buffer_for(
            work_buffers,
            fold.train_distances[0].shape,
            fold.train_distances[0].dtype,
            "component",
        ),
    )
    if fold.task_kernel is None:
        K_train[np.diag_indices_from(K_train)] += alpha

        cholesky_factor = cho_factor(
            K_train,
            lower=True,
            overwrite_a=True,
            check_finite=False,
        )
        dual_coef = cho_solve(
            cholesky_factor,
            fold.y_train_transformed,
            check_finite=False,
        )
    else:
        dual_coef = solve_task_kernel(K_train, fold.y_train_transformed, alpha, fold.task_kernel)
    K_validation = composite_kernel_from_distances(
        fold.validation_train_distances,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        out=work_buffer_for(
            work_buffers,
            fold.validation_train_distances[0].shape,
            fold.validation_train_distances[0].dtype,
            "total",
        ),
        temp=work_buffer_for(
            work_buffers,
            fold.validation_train_distances[0].shape,
            fold.validation_train_distances[0].dtype,
            "component",
        ),
    )
    y_pred_transformed = K_validation @ dual_coef
    if fold.baseline_validation is not None:
        y_pred_transformed = y_pred_transformed + fold.baseline_validation
    return inverse_transform_target(fold.target_transformer, y_pred_transformed)


def predict_fold_from_distances_pytorch(
    fold: FoldDistanceCache,
    *,
    alpha: float,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
    device: str | None = "auto",
    dtype=None,
) -> NDArray:
    from composite_krr.backends.torch_scoring import (
        predict_fold_from_distances_pytorch as _impl,
    )

    return _impl(
        fold,
        alpha=alpha,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
        device=device,
        dtype=dtype,
    )


def composite_kernel_from_distances(
    distances: list[NDArray],
    *,
    gammas: list[float],
    weights: list[float],
    kernel_types: list[str],
    kernel_products=(),
    out: NDArray | None = None,
    temp: NDArray | None = None,
) -> NDArray:
    if not distances:
        raise ValueError("At least one distance matrix is required.")
    products = validate_kernel_parameters(gammas, weights, len(distances), kernel_products)
    if not (len(distances) == len(gammas) == len(kernel_types)):
        raise ValueError("distances, gammas, and kernel_types must have matching lengths.")

    first_distance = distances[0]
    if products:
        for distance, kernel_type in zip(distances, kernel_types):
            distance_spec_for_kernel(kernel_type)
            if distance.shape != first_distance.shape:
                raise ValueError("All distance matrices must have the same shape.")
        if out is not None and out.shape != first_distance.shape:
            raise ValueError("out must have the same shape as the distances.")
        return mix_kernel_terms(
            (radial_numpy(d, g, k) for d, g, k in zip(distances, gammas, kernel_types)),
            weights, products, out=out,
        )
    if out is None:
        out = np.empty_like(first_distance)
    elif out.shape != first_distance.shape:
        raise ValueError(f"out has shape {out.shape}, expected {first_distance.shape}.")

    if len(distances) > 1:
        if temp is None:
            temp = np.empty_like(first_distance)
        elif temp.shape != first_distance.shape:
            raise ValueError(
                f"temp has shape {temp.shape}, expected {first_distance.shape}."
            )

    for component_index, (distance, gamma, weight, kernel_type) in enumerate(
        zip(distances, gammas, weights, kernel_types)
    ):
        if gamma < 0:
            raise ValueError(f"gamma must be non-negative, got {gamma}.")
        if weight < 0:
            raise ValueError(f"kernel weight must be non-negative, got {weight}.")
        if distance.shape != first_distance.shape:
            raise ValueError(
                "All distance matrices in one composite kernel must have the same "
                f"shape; got {distance.shape} and {first_distance.shape}."
            )

        distance_spec_for_kernel(kernel_type)
        component = out if component_index == 0 else temp
        radial_numpy(distance, gamma, kernel_type, out=component)
        component *= weight

        if component_index > 0:
            out += component

    return out


def composite_kernel_from_distances_pytorch(
    distances,
    *,
    gammas,
    weights,
    kernel_types: list[str],
    kernel_products=(),
):
    from composite_krr.backends.torch_prediction import (
        composite_kernel_from_distances_pytorch as _impl,
    )

    return _impl(
        distances,
        gammas=gammas,
        weights=weights,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
    )


def thread_kernel_work_buffers() -> dict:
    buffers = getattr(_kernel_work_buffers, "buffers", None)
    if buffers is None:
        buffers = {}
        _kernel_work_buffers.buffers = buffers

    return buffers


def work_buffer_for(
    buffers: dict,
    shape: tuple[int, ...],
    dtype: np.dtype | type | str,
    role: str,
) -> NDArray:
    dtype = np.dtype(dtype)
    key = (shape, dtype.str, role)
    buffer = buffers.get(key)
    if buffer is None:
        buffer = np.empty(shape, dtype=dtype)
        buffers[key] = buffer
    return buffer
