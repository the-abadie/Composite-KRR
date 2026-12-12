"""Choose the fold cache, prepare alternate distances and release device storage."""
import gc
import logging
from time import perf_counter

import numpy as np

from composite_krr.cv.cache import build_distance_cache
from composite_krr.cv.nystrom_cache import build_nystrom_distance_cache
from composite_krr.cv.nystrom_folds import is_nystrom_distance_cache
from composite_krr.cv.nystrom_torch import nystrom_cache_to_pytorch
from composite_krr.cv.scoring import (
    normalize_cached_scoring_backend,
)
from composite_krr.cv.targets import extract_regressor, extract_target_transformer
from composite_krr.estimators.inputs import resolve_sequence
from composite_krr.kernels.functions import UnsupportedDistanceKernelError
from composite_krr.reporting.logging_utils import time_dif

time_log = logging.getLogger("timing")

logger = logging.getLogger("search")



def _prepare_search_cache(
    estimator, X, y, cv, *, enabled, using_nystrom, mixture, search_output_dir,
    n_components, block_size, dtype, n_jobs, memory_fraction, storage,
    cached_scoring_backend, pytorch_device, pytorch_devices, stage_clock,
):
    """Build the training and scoring caches and record the cost of this stage."""
    if not enabled:
        return None, None, (0.0, 0.0, "Distance Matrix Pre-Caching (Skipped)")

    start = stage_clock()
    backend = dict(cached_scoring_backend=cached_scoring_backend, pytorch_device=pytorch_device,
                   pytorch_devices=pytorch_devices, dtype=dtype)
    options = dict(n_components=n_components, block_size=block_size, n_jobs=n_jobs,
                   memory_fraction=memory_fraction, **backend)
    if using_nystrom:
        distance_cache = _maybe_build_nystrom_distance_cache(estimator, X, y, cv, **options)
        scoring_cache = distance_cache
        label = "Nyström Landmark Distance Pre-Caching"
    else:
        distance_cache = _maybe_build_distance_cache(
            estimator, X, y, cv, exclude_constant_blocks=mixture, storage=storage, **options,
        )
        scoring_cache = _prepare_scoring_distance_cache(distance_cache, **backend)
        label = "Distance Matrix Pre-Caching"
    if getattr(estimator, "readout", None) is not None and search_output_dir is not None:
        if distance_cache is None:
            raise ValueError("Extensive readout evidence requires the exact distance cache")
        from composite_krr.data.readout import save_cv_readouts
        save_cv_readouts(distance_cache, search_output_dir)
    end = stage_clock()
    if distance_cache is None:
        label += " (Unavailable)"
    time_log.info("Kernel cache preparation completed in %s.", time_dif(start, end))
    return distance_cache, scoring_cache, (start, end, label)


def _maybe_build_nystrom_distance_cache(
    estimator,
    X,
    y,
    cv,
    *,
    n_components: int,
    block_size: int,
    dtype: np.dtype | type | str,
    n_jobs: int | None,
    memory_fraction: float,
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
):
    regressor = extract_regressor(estimator)
    names = resolve_sequence("names", regressor.names, n_components, "desc")
    kernel_types = resolve_sequence(
        "kernel_types", regressor.kernel_types, n_components, "rbf"
    )
    normalizations = resolve_sequence(
        "normalizations", regressor.normalizations, n_components, "none"
    )
    pca_components = resolve_sequence(
        "pca_components",
        getattr(regressor, "pca_components", None),
        n_components,
        None,
    )
    pca_whiten = resolve_sequence(
        "pca_whiten",
        getattr(regressor, "pca_whiten", False),
        n_components,
        False,
    )
    target_transformer = extract_target_transformer(estimator)
    distance_backend = normalize_cached_scoring_backend(cached_scoring_backend)

    try:
        return build_nystrom_distance_cache(
            X,
            y,
            cv,
            names=names,
            kernel_products=getattr(regressor, "kernel_products", None),
            kernel_types=kernel_types,
            normalizations=normalizations,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            target_transformer=target_transformer,
            n_landmarks=regressor.n_landmarks,
            landmark_selection=regressor.landmark_selection,
            batch_size=regressor.batch_size,
            eigenvalue_floor=regressor.eigenvalue_floor,
            random_state=regressor.random_state,
            block_size=block_size,
            dtype=np.dtype(dtype),
            n_jobs=n_jobs,
            memory_fraction=memory_fraction,
            distance_backend=distance_backend,
            pytorch_device=pytorch_device,
            pytorch_devices=pytorch_devices,
        )
    except UnsupportedDistanceKernelError as exc:
        logger.info(f"Nyström distance cache disabled: {exc}")
        return None


def _maybe_build_distance_cache(
    estimator,
    X,
    y,
    cv,
    *,
    exclude_constant_blocks=False,
    n_components: int,
    block_size: int,
    dtype: np.dtype | type | str,
    n_jobs: int | None,
    memory_fraction: float,
    storage: str = "device",
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
):
    regressor = extract_regressor(estimator)
    names = resolve_sequence("names", regressor.names, n_components, "desc")
    kernel_types = resolve_sequence(
        "kernel_types", regressor.kernel_types, n_components, "rbf"
    )
    normalizations = resolve_sequence(
        "normalizations", regressor.normalizations, n_components, "none"
    )
    pca_components = resolve_sequence(
        "pca_components",
        getattr(regressor, "pca_components", None),
        n_components,
        None,
    )
    pca_whiten = resolve_sequence(
        "pca_whiten",
        getattr(regressor, "pca_whiten", False),
        n_components,
        False,
    )
    target_transformer = extract_target_transformer(estimator)
    distance_backend = normalize_cached_scoring_backend(cached_scoring_backend)

    try:
        return build_distance_cache(
            X,
            y,
            cv,
            names=names,
            linear_baseline=getattr(regressor, "linear_baseline", None),
            target_readout=getattr(estimator, "readout", None),
            exclude_constant_blocks=exclude_constant_blocks,
            kernel_products=getattr(regressor, "kernel_products", None),
            kernel_types=kernel_types,
            normalizations=normalizations,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            target_transformer=target_transformer,
            block_size=block_size,
            dtype=np.dtype(dtype),
            n_jobs=n_jobs,
            memory_fraction=memory_fraction,
            distance_backend=distance_backend,
            storage=storage,
            pytorch_device=pytorch_device,
            pytorch_devices=pytorch_devices,
        )
    except UnsupportedDistanceKernelError as exc:
        logger.info(f"Distance cache disabled: {exc}")
        return None


def _prepare_scoring_distance_cache(
    distance_cache,
    *,
    cached_scoring_backend: str,
    pytorch_device: str | None,
    pytorch_devices,
    dtype,
):
    if distance_cache is None:
        return None
    if is_nystrom_distance_cache(distance_cache):
        if normalize_cached_scoring_backend(cached_scoring_backend) == "numpy":
            return distance_cache
        if distance_cache.backend == "pytorch":
            return distance_cache
        logger.info(
            "Transferring Nyström distance cache to PyTorch device %s.",
            pytorch_device,
        )
        return nystrom_cache_to_pytorch(
            distance_cache,
            device=pytorch_device,
            devices=pytorch_devices,
            dtype=dtype,
        )

    if normalize_cached_scoring_backend(cached_scoring_backend) == "numpy":
        return distance_cache

    from composite_krr.backends.torch_cache import (
        TorchDistanceCache,
        distance_cache_to_pytorch,
    )

    if isinstance(distance_cache, TorchDistanceCache):
        return distance_cache

    logger.debug(
        "Transferring distance cache to PyTorch device %s for cached scoring.",
        pytorch_device,
    )
    return distance_cache_to_pytorch(
        distance_cache,
        device=pytorch_device,
        devices=pytorch_devices,
        dtype=dtype,
    )


def _cache_distance_dtype(cache):
    distance = cache.folds[0].train_distances[0]
    dtype = getattr(distance, "dtype", None)
    if dtype is not None:
        return dtype
    return np.asarray(distance).dtype


def _release_cached_scoring_memory(*, cached_scoring_backend: str, stage_clock=perf_counter) -> list[tuple[float, float, str]]:
    time_log.debug("Collecting Python garbage before refit.")
    start = stage_clock()
    gc.collect()
    timings = [(start, stage_clock(), "Training: Python Garbage Collection")]
    if normalize_cached_scoring_backend(cached_scoring_backend) != "pytorch":
        return timings

    try:
        from composite_krr.backends.torch_runtime import require_torch

        torch = require_torch()
    except ImportError:
        return timings

    if torch.cuda.is_available():
        time_log.debug("Trimming the PyTorch CUDA allocator before refit.")
        start = stage_clock()
        for device_index in range(torch.cuda.device_count()):
            with torch.cuda.device(device_index):
                torch.cuda.empty_cache()
        timings.append((start, stage_clock(), "Training: CUDA Allocator Trim"))
    return timings


def alternate_builder(X, y, distance_cache, scoring_distance_cache, source_blocks, *,
                      distance_block_size, distance_dtype, distance_cache_n_jobs,
                      distance_cache_memory_fraction, distance_cache_storage,
                      cached_scoring_backend, pytorch_device, pytorch_devices):
    """Reuse the ordered splits without retaining the full incumbent distance cache."""
    from sklearn.model_selection import check_cv
    # Reuse the actual ordered folds, including for stateful splitters.
    splits = [(fold.train_indices, fold.validation_indices) for fold in distance_cache.folds]
    frozen_cv = check_cv(splits)
    blocks = np.asarray(X, dtype=object)

    metadata = {key: getattr(scoring_distance_cache, key) for key in
                ("names", "normalizations", "pca_components", "pca_whiten")}
    # Keep the incumbent and one alternate block. Winning distances replace
    # their predecessors before preparing the next block, including on CUDA.
    def build_alternate(index, family, *, fold_index=None):
        source_index = source_blocks[index]
        alternate = build_distance_cache(
            blocks[:, source_index:source_index + 1], y,
            frozen_cv if fold_index is None else check_cv([splits[fold_index]]),
            names=[metadata["names"][index]], kernel_types=[family],
            normalizations=[metadata["normalizations"][index]],
            pca_components=[metadata["pca_components"][index]],
            pca_whiten=[metadata["pca_whiten"][index]],
            block_size=distance_block_size, dtype=distance_dtype, n_jobs=distance_cache_n_jobs,
            memory_fraction=distance_cache_memory_fraction, storage=distance_cache_storage,
            distance_backend=normalize_cached_scoring_backend(cached_scoring_backend),
            pytorch_device=pytorch_device, pytorch_devices=pytorch_devices,
        )
        return _prepare_scoring_distance_cache(
            alternate, cached_scoring_backend=cached_scoring_backend, pytorch_device=pytorch_device,
            pytorch_devices=pytorch_devices, dtype=distance_dtype,
        )

    return build_alternate, frozen_cv
