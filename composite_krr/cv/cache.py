import logging

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from composite_krr.cv.folds import (
    DistanceCache,
    assemble_fold_distance_caches,
    build_component_fold_distance_cache,
    build_fold_distance_metadata,
)
from composite_krr.cv.resources import (
    available_memory_bytes,
    estimate_distance_cache_nbytes,
    normalize_distance_backend,
    pytorch_device_for_fold,
    resolve_cache_n_jobs,
    resolve_cache_pytorch_devices,
    validate_distance_cache_memory,
)
from composite_krr.data.blocks import unpack_sample_matrix
from composite_krr.data.target_arrays import (
    as_target_array,
)
from composite_krr.estimators.inputs import resolve_sequence
from composite_krr.kernels.functions import (
    distance_spec_for_kernel,
)
from composite_krr.kernels.mixing import resolve_kernel_products

logger = logging.getLogger("kernel-cache")


def _constant_block(block):
    """Exact equality in working precision, with bounded temporary space."""
    return bool(len(block) and np.isfinite(block[0]).all() and all(
        np.all(block[start:start + 256] == block[0])
        for start in range(1, len(block), 256)
    ))


def build_distance_cache(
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
    block_size: int = 1024,
    dtype: np.dtype | type = np.float64,
    use_scipy_for_p1_p2: bool = True,
    n_jobs: int | None = -1,
    memory_fraction: float = 0.80,
    distance_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
    storage: str = "device",
    kernel_products=None,
    linear_baseline=None,
    target_readout=None,
    exclude_constant_blocks: bool = False,
) -> DistanceCache:
    kernel_products = resolve_kernel_products(kernel_products, len(names))
    dtype = np.dtype(dtype)
    distance_backend = normalize_distance_backend(distance_backend)
    if storage not in {"device", "host", "device_packed"}:
        raise ValueError("Unknown distance-cache storage mode.")
    X_blocks = unpack_sample_matrix(X, dtype=dtype)
    if linear_baseline is not None and linear_baseline not in names:
        raise ValueError("linear_baseline must name a descriptor block")
    baseline_block = None if linear_baseline is None else X_blocks[names.index(linear_baseline)]
    if target_readout is not None and linear_baseline is not None:
        raise ValueError("Use target_readout or linear_baseline, not both")
    y = as_target_array(y, dtype=dtype)
    if not 0 < memory_fraction <= 1:
        raise ValueError("memory_fraction must be in (0, 1].")
    if n_jobs == 0:
        raise ValueError("n_jobs must be None or a non-zero int.")

    if len(X_blocks) != len(names):
        raise ValueError(
            f"Expected {len(names)} descriptor blocks, got {len(X_blocks)}."
        )
    if y.shape[0] != X_blocks[0].shape[0]:
        raise ValueError(f"X has {X_blocks[0].shape[0]} samples, but y has {y.shape[0]}.")
    pca_components = resolve_sequence(
        "pca_components",
        pca_components,
        len(names),
        None,
    )
    pca_whiten = resolve_sequence("pca_whiten", pca_whiten, len(names), False)
    if not (
        len(names)
        == len(kernel_types)
        == len(normalizations)
        == len(pca_components)
        == len(pca_whiten)
    ):
        raise ValueError(
            "names, kernel_types, normalizations, pca_components, and "
            "pca_whiten must have the same length."
        )

    readout_names = names
    source_blocks = None
    if exclude_constant_blocks:
        if kernel_products:
            raise ValueError("Constant-block exclusion requires an additive kernel mixture")
        source_blocks = tuple(i for i, block in enumerate(X_blocks) if not _constant_block(block))
        if not source_blocks:
            raise ValueError("All descriptor blocks are constant on the training split")
        X_blocks, names, kernel_types, normalizations, pca_components, pca_whiten = (
            [values[i] for i in source_blocks]
            for values in (X_blocks, names, kernel_types, normalizations, pca_components, pca_whiten)
        )

    specs = [distance_spec_for_kernel(kernel_type) for kernel_type in kernel_types]
    fold_indices = [
        (np.asarray(train_idx, dtype=int), np.asarray(validation_idx, dtype=int))
        for train_idx, validation_idx in cv.split(X, y)
    ]
    estimated_nbytes = estimate_distance_cache_nbytes(
        fold_indices,
        n_components=len(names),
        dtype=dtype,
    )
    available_memory_nbytes = available_memory_bytes()
    memory_budget_nbytes = (
        None
        if available_memory_nbytes is None
        else int(available_memory_nbytes * memory_fraction)
    )
    validate_distance_cache_memory(
        estimated_nbytes=estimated_nbytes,
        available_memory_nbytes=available_memory_nbytes,
        memory_budget_nbytes=memory_budget_nbytes,
        memory_fraction=memory_fraction,
    )

    fold_metadata = [
        build_fold_distance_metadata(
            fold_id=fold_id,
            train_idx=train_idx,
            validation_idx=validation_idx,
            y=y,
            target_transformer=target_transformer,
            dtype=dtype,
            baseline_block=baseline_block,
            target_readout=target_readout,
            readout_X=X,
            readout_names=readout_names,
        )
        for fold_id, (train_idx, validation_idx) in enumerate(
            fold_indices,
            start=1,
        )
    ]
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
    if resolved_pytorch_devices and storage == "device_packed":
        from composite_krr.cv.memory import estimate
        estimate(fold_indices, len(names), dtype.itemsize, resolved_pytorch_devices[0], logger)
    logger.debug(
        "Estimated distance cache memory: %.2f MiB.",
        estimated_nbytes / (1024**2),
    )
    if memory_budget_nbytes is not None:
        logger.debug(
            "Distance cache memory budget: %.2f MiB "
            "(%.0f%% of currently available memory).",
            memory_budget_nbytes / (1024**2),
            100 * memory_fraction,
        )
    logger.debug(
        "Precomputing %s fold x %s descriptor distance cache with %s "
        "backend and %s worker thread(s).",
        len(fold_metadata),
        len(X_blocks),
        distance_backend,
        cache_n_jobs,
    )

    if cache_n_jobs == 1:
        component_results = [
            build_component_fold_distance_cache(
                fold_index=fold_index,
                component_index=component_index,
                train_idx=metadata.train_indices,
                validation_idx=metadata.validation_indices,
                X_block=X_block,
                normalization=normalization,
                pca_components=pca_component,
                pca_whiten=pca_whiten_block,
                spec=spec,
                block_size=block_size,
                dtype=dtype,
                use_scipy_for_p1_p2=use_scipy_for_p1_p2,
                distance_backend=distance_backend,
                storage=storage,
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
            ) in enumerate(
                zip(X_blocks, normalizations, pca_components, pca_whiten, specs)
            )
        ]
    else:
        with threadpool_limits(limits=1):
            component_results = Parallel(n_jobs=cache_n_jobs, prefer="threads")(
                delayed(build_component_fold_distance_cache)(
                    fold_index=fold_index,
                    component_index=component_index,
                    train_idx=metadata.train_indices,
                    validation_idx=metadata.validation_indices,
                    X_block=X_block,
                    normalization=normalization,
                    pca_components=pca_component,
                    pca_whiten=pca_whiten_block,
                    spec=spec,
                    block_size=block_size,
                    dtype=dtype,
                    use_scipy_for_p1_p2=use_scipy_for_p1_p2,
                    distance_backend=distance_backend,
                    storage=storage,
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
                ) in enumerate(
                    zip(X_blocks, normalizations, pca_components, pca_whiten, specs)
                )
            )

    folds = assemble_fold_distance_caches(
        fold_metadata,
        component_results,
        n_components=len(X_blocks),
        storage=storage,
    )

    cache = DistanceCache(
        folds=folds,
        names=list(names),
        kernel_types=list(kernel_types),
        normalizations=list(normalizations),
        pca_components=list(pca_components),
        pca_whiten=list(pca_whiten),
        estimated_nbytes=estimated_nbytes,
        available_memory_nbytes=available_memory_nbytes,
        memory_budget_nbytes=memory_budget_nbytes,
        n_jobs=cache_n_jobs,
        kernel_products=kernel_products,
        linear_baseline=linear_baseline,
        target_readout=target_readout,
        source_blocks=source_blocks,
    )
    logger.debug(
        "Precomputed %s fold distance cache using %.2f MiB.",
        len(cache.folds),
        cache.nbytes / (1024**2),
    )
    return cache
