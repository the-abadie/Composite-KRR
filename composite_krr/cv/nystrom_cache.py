
import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from composite_krr.cv.nystrom_folds import (
    NystromDistanceCache,
    assemble_nystrom_distance_caches,
    build_component_fold_nystrom_distance_cache,
    build_nystrom_fold_metadata,
    estimate_nystrom_cache_nbytes,
    validate_nystrom_cache_memory,
)
from composite_krr.cv.nystrom_torch import nystrom_cache_to_pytorch
from composite_krr.cv.resources import (
    available_memory_bytes,
    normalize_distance_backend,
    pytorch_device_for_fold,
    resolve_cache_n_jobs,
    resolve_cache_pytorch_devices,
)
from composite_krr.data.blocks import unpack_sample_matrix
from composite_krr.data.target_arrays import as_target_array
from composite_krr.estimators.inputs import resolve_sequence
from composite_krr.kernels.functions import (
    distance_spec_for_kernel,
)
from composite_krr.kernels.mixing import resolve_kernel_products


def build_nystrom_distance_cache(
    X,
    y,
    cv,
    *,
    names: list[str],
    kernel_types: list[str],
    normalizations: list[str],
    pca_components=None,
    pca_whiten=False,
    target_transformer=None,
    n_landmarks: int,
    landmark_selection: str,
    batch_size: int,
    eigenvalue_floor: float,
    random_state=None,
    block_size: int = 1024,
    dtype: np.dtype | type = np.float64,
    use_scipy_for_p1_p2: bool = True,
    n_jobs: int | None = -1,
    memory_fraction: float = 0.80,
    distance_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
    kernel_products=None,
) -> NystromDistanceCache:
    kernel_products = resolve_kernel_products(kernel_products, len(names))
    dtype = np.dtype(dtype)
    distance_backend = normalize_distance_backend(distance_backend)
    X_blocks = unpack_sample_matrix(X, dtype=dtype)
    y = as_target_array(y, dtype=dtype)
    if type(n_landmarks) is not int or n_landmarks <= 0:
        raise ValueError("n_landmarks must be a positive int.")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive int.")
    if eigenvalue_floor < 0:
        raise ValueError("eigenvalue_floor must be non-negative.")
    if not 0 < memory_fraction <= 1:
        raise ValueError("memory_fraction must be in (0, 1].")
    if n_jobs == 0:
        raise ValueError("n_jobs must be None or a non-zero int.")

    pca_components = resolve_sequence("pca_components", pca_components, len(names), None)
    pca_whiten = resolve_sequence("pca_whiten", pca_whiten, len(names), False)
    if not (
        len(X_blocks)
        == len(names)
        == len(kernel_types)
        == len(normalizations)
        == len(pca_components)
        == len(pca_whiten)
    ):
        raise ValueError(
            "descriptor blocks, names, kernel_types, normalizations, "
            "pca_components, and pca_whiten must have matching lengths."
        )
    if y.shape[0] != X_blocks[0].shape[0]:
        raise ValueError(f"X has {X_blocks[0].shape[0]} samples, but y has {y.shape[0]}.")

    specs = [distance_spec_for_kernel(kernel_type) for kernel_type in kernel_types]
    fold_indices = [
        (np.asarray(train_idx, dtype=int), np.asarray(validation_idx, dtype=int))
        for train_idx, validation_idx in cv.split(X, y)
    ]
    fold_metadata = [
        build_nystrom_fold_metadata(
            fold_id=fold_id,
            train_idx=train_idx,
            validation_idx=validation_idx,
            y=y,
            target_transformer=target_transformer,
            dtype=dtype,
            n_landmarks=n_landmarks,
            landmark_selection=landmark_selection,
            random_state=random_state,
        )
        for fold_id, (train_idx, validation_idx) in enumerate(fold_indices, start=1)
    ]
    estimated_nbytes = estimate_nystrom_cache_nbytes(
        fold_metadata,
        n_components=len(names),
        dtype=dtype,
    )
    available_memory_nbytes = available_memory_bytes()
    memory_budget_nbytes = (
        None
        if available_memory_nbytes is None
        else int(available_memory_nbytes * memory_fraction)
    )
    validate_nystrom_cache_memory(
        estimated_nbytes=estimated_nbytes,
        available_memory_nbytes=available_memory_nbytes,
        memory_budget_nbytes=memory_budget_nbytes,
        memory_fraction=memory_fraction,
    )

    n_cache_tasks = len(fold_metadata) * len(X_blocks)
    cache_n_jobs = resolve_cache_n_jobs(n_jobs, n_tasks=n_cache_tasks)
    if distance_backend == "pytorch":
        cache_n_jobs = 1
    resolved_pytorch_devices = resolve_cache_pytorch_devices(
        distance_backend=distance_backend,
        pytorch_device=pytorch_device,
        pytorch_devices=pytorch_devices,
        n_folds=len(fold_metadata),
    )

    if cache_n_jobs == 1:
        component_results = [
            build_component_fold_nystrom_distance_cache(
                fold_index=fold_index,
                component_index=component_index,
                train_idx=metadata.train_indices,
                validation_idx=metadata.validation_indices,
                landmark_local_indices=metadata.landmark_local_indices,
                X_block=X_block,
                normalization=normalization,
                pca_components=pca_component,
                pca_whiten=pca_whiten_block,
                spec=spec,
                block_size=block_size,
                dtype=dtype,
                use_scipy_for_p1_p2=use_scipy_for_p1_p2,
                distance_backend=distance_backend,
                pytorch_device=pytorch_device_for_fold(
                    resolved_pytorch_devices,
                    fold_index,
                    pytorch_device,
                ),
            )
            for fold_index, metadata in enumerate(fold_metadata)
            for component_index, (
                X_block,
                normalization,
                pca_component,
                pca_whiten_block,
                spec,
            ) in enumerate(zip(X_blocks, normalizations, pca_components, pca_whiten, specs))
        ]
    else:
        with threadpool_limits(limits=1):
            component_results = Parallel(n_jobs=cache_n_jobs, prefer="threads")(
                delayed(build_component_fold_nystrom_distance_cache)(
                    fold_index=fold_index,
                    component_index=component_index,
                    train_idx=metadata.train_indices,
                    validation_idx=metadata.validation_indices,
                    landmark_local_indices=metadata.landmark_local_indices,
                    X_block=X_block,
                    normalization=normalization,
                    pca_components=pca_component,
                    pca_whiten=pca_whiten_block,
                    spec=spec,
                    block_size=block_size,
                    dtype=dtype,
                    use_scipy_for_p1_p2=use_scipy_for_p1_p2,
                    distance_backend=distance_backend,
                    pytorch_device=pytorch_device,
                )
                for fold_index, metadata in enumerate(fold_metadata)
                for component_index, (
                    X_block,
                    normalization,
                    pca_component,
                    pca_whiten_block,
                    spec,
                ) in enumerate(zip(X_blocks, normalizations, pca_components, pca_whiten, specs))
            )

    cache = NystromDistanceCache(
        folds=assemble_nystrom_distance_caches(
            fold_metadata,
            component_results,
            n_components=len(X_blocks),
            batch_size=batch_size,
            eigenvalue_floor=float(eigenvalue_floor),
        ),
        names=list(names),
        kernel_types=list(kernel_types),
        normalizations=list(normalizations),
        pca_components=list(pca_components),
        pca_whiten=list(pca_whiten),
        n_landmarks=int(n_landmarks),
        landmark_selection=str(landmark_selection),
        batch_size=int(batch_size),
        eigenvalue_floor=float(eigenvalue_floor),
        backend="numpy",
        estimated_nbytes=estimated_nbytes,
        available_memory_nbytes=available_memory_nbytes,
        memory_budget_nbytes=memory_budget_nbytes,
        n_jobs=cache_n_jobs,
        kernel_products=kernel_products,
    )
    if distance_backend == "pytorch":
        return nystrom_cache_to_pytorch(
            cache,
            device=pytorch_device,
            devices=pytorch_devices,
            dtype=dtype,
        )
    return cache
