"""Assemble batched kernels, solve and predict for a cached fold."""
from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from composite_krr.backends.packed_distances import PackedDistances, dense_distance
from composite_krr.backends.torch_cache import TorchFoldDistanceCache
from composite_krr.backends.torch_runtime import (
    require_torch,
)
from composite_krr.kernels.functions import distance_spec_for_kernel, radial_torch
from composite_krr.kernels.mixing import mix_kernel_terms, resolve_kernel_products
from composite_krr.kernels.task import solve_task_kernel


def composite_kernel_from_distances_pytorch(
    distances: list[Any],
    *,
    gammas,
    weights,
    kernel_types: list[str],
    kernel_products=(),
    device=None,
):
    if not distances:
        raise ValueError("At least one distance matrix is required.")
    if not (len(distances) == len(kernel_types)):
        raise ValueError("distances and kernel_types must have matching lengths.")

    torch = require_torch()
    first_distance = distances[0]
    device = first_distance.device if device is None else torch.device(device)
    gammas = torch.as_tensor(
        gammas,
        dtype=first_distance.dtype,
        device=device,
    )
    weights = torch.as_tensor(
        weights,
        dtype=first_distance.dtype,
        device=device,
    )

    single_candidate = gammas.ndim == 1
    if single_candidate:
        gammas = gammas.reshape(1, -1)
    if weights.ndim == 1:
        weights = weights.reshape(1, -1)

    products = resolve_kernel_products(kernel_products, len(distances))
    if gammas.ndim != 2 or gammas.shape[1] != len(distances):
        raise ValueError(f"Expected {len(distances)} gamma columns.")
    expected_weights = (gammas.shape[0], len(distances) + len(products))
    if tuple(weights.shape) != expected_weights:
        raise ValueError(f"weights must have shape {expected_weights}.")
    # Values are validated at the estimator/candidate boundary on the CPU;
    # avoid synchronizing the device for every streamed kernel batch.
    for distance, kernel_type in zip(distances, kernel_types):
        if distance.shape != first_distance.shape:
            raise ValueError("All distance matrices must have the same shape.")
        distance_spec_for_kernel(kernel_type)
    additive = not products and not torch.is_grad_enabled()
    if additive and isinstance(first_distance, PackedDistances) and all(
        isinstance(d, PackedDistances) and d.panel_size == first_distance.panel_size
        and d.device == device for d in distances
    ):
        # One contiguous elementwise operation per block, across all panels.
        blocks = (d.values.view(1, -1) for d in distances)
        packed = _additive_kernel(blocks, gammas, weights, torch, kernel_types)
        out = first_distance.unpack(packed.squeeze(1))
    else:
        # Stream host or mixed-layout distances one block at a time.
        from composite_krr.cv_memory import compute_matrix
        blocks = (compute_matrix(dense_distance(d), device) for d in distances)
        if additive:
            out = _additive_kernel(blocks, gammas, weights, torch, kernel_types)
        else:
            out = mix_kernel_terms(
                (radial_torch(distance.unsqueeze(0), gammas[:, i, None, None], kernel_types[i])
                 for i, distance in enumerate(blocks)),
                [weights[:, i, None, None] for i in range(weights.shape[1])],
                products,
            )
    return out[0] if single_candidate else out


def _additive_kernel(blocks, gammas, weights, torch, kernel_types):
    out = radial_torch(next(blocks), gammas[:, 0, None, None], kernel_types[0])
    out.mul_(weights[:, 0, None, None])
    if gammas.shape[1] > 1:
        term = torch.empty_like(out)
        for i, distance in enumerate(blocks, start=1):
            radial_torch(distance, gammas[:, i, None, None], kernel_types[i], out=term)
            out.addcmul_(term, weights[:, i, None, None])
            del distance
    return out


def _predict_batch_from_torch_fold(
    fold: TorchFoldDistanceCache,
    *,
    alphas: NDArray,
    gammas: NDArray,
    weights: NDArray,
    kernel_types: list[str],
    kernel_products=(),
):
    torch = require_torch()
    alphas_t = torch.as_tensor(
        alphas,
        dtype=fold.y_train_transformed.dtype,
        device=fold.y_train_transformed.device,
    ).reshape(-1)
    gammas_t = torch.as_tensor(
        gammas,
        dtype=fold.y_train_transformed.dtype,
        device=fold.y_train_transformed.device,
    )
    weights_t = torch.as_tensor(
        weights,
        dtype=fold.y_train_transformed.dtype,
        device=fold.y_train_transformed.device,
    )

    K_train = composite_kernel_from_distances_pytorch(
        fold.train_distances,
        device=alphas_t.device,
        gammas=gammas_t,
        weights=weights_t,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
    )

    y_train = fold.y_train_transformed
    if y_train.ndim == 1:
        y_train = y_train.reshape(-1, 1)
    rhs = y_train.unsqueeze(0).expand(K_train.shape[0], -1, -1).contiguous()
    if fold.task_kernel is None:
        K_train.diagonal(dim1=-2, dim2=-1).add_(alphas_t[:, None])
        dual_coef = _cholesky_solve_spd_batch(K_train, rhs)
    else:
        dual_coef = solve_task_kernel(K_train, rhs, alphas_t[:, None, None], fold.task_kernel)

    K_validation = composite_kernel_from_distances_pytorch(
        fold.validation_train_distances,
        device=alphas_t.device,
        gammas=gammas_t,
        weights=weights_t,
        kernel_types=kernel_types,
        kernel_products=kernel_products,
    )
    return torch.bmm(K_validation, dual_coef)


def _cholesky_solve_spd_batch(K_train, rhs):
    torch = require_torch()
    if not K_train.is_contiguous():
        K_train = K_train.contiguous()
    if not rhs.is_contiguous():
        rhs = rhs.contiguous()
    factor, info = torch.linalg.cholesky_ex(K_train, upper=False, check_errors=False)
    if bool(torch.any(info != 0).item()):
        raise RuntimeError("Cholesky factorization failed for one or more candidates.")
    try:
        return torch.cholesky_solve(rhs, factor, upper=False)
    except RuntimeError as exc:
        if _is_cuda_invalid_argument_error(exc):
            raise RuntimeError(
                "CUDA cholesky_solve failed with invalid argument. This can "
                "happen with batched CUDA linear algebra layouts; retrying the "
                "candidate batch one candidate at a time."
            ) from exc
        raise


def _is_cuda_invalid_argument_error(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return "cuda" in message and "invalid argument" in message
