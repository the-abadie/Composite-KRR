from dataclasses import dataclass
import logging
import os
import platform
import re
import subprocess
import threading
from time import perf_counter

from joblib import Parallel, delayed, effective_n_jobs
from composite_krr.kernels.metrics import FeatureMap, metric_of
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from composite_krr.estimators.inputs import (
    normalize_compute_backend,
    resolve_kernel_hyperparameters as resolve_kernel_hyperparameters,
    resolve_sequence,
    unpack_sample_matrix,
)
from composite_krr.kernels.functions import (
    KernelDistanceSpec,
    radial_numpy,
    UnsupportedDistanceKernelError as UnsupportedDistanceKernelError,
    distance_spec_for_kernel,
    pairwise_cross_lp_distance,
    pairwise_cross_lp_distance_pytorch,
    pairwise_self_lp_distance,
    pairwise_self_lp_distance_pytorch,
)
from composite_krr.data.preprocessing import BoundedYeoJohnsonTransformer, make_data_preprocessor
from composite_krr.data.target_arrays import (
    align_targets_for_scoring,
    as_target_array,
    as_target_matrix,
)
from composite_krr.kernels.mixing import mix_kernel_terms, resolve_kernel_products, validate_kernel_parameters
from composite_krr.kernels.task import solve_task_kernel
from composite_krr.estimators.baseline import fit_linear_baseline, predict_linear_baseline

logger = logging.getLogger("kernel-cache")
_kernel_work_buffers = threading.local()


@dataclass(frozen=True)
class FoldDistanceCache:
    fold_id: int
    train_indices: NDArray
    validation_indices: NDArray
    train_distances: list[object]
    validation_train_distances: list[object]
    y_train_transformed: NDArray
    y_validation: NDArray
    target_transformer: object | None
    baseline_validation: NDArray | None = None
    storage: str = "device"
    task_kernel: NDArray | None = None
    prior_medians: tuple = ()


@dataclass(frozen=True)
class _FoldDistanceMetadata:
    fold_id: int
    train_indices: NDArray
    validation_indices: NDArray
    y_train_transformed: NDArray
    y_validation: NDArray
    target_transformer: object | None
    baseline_validation: NDArray | None = None


@dataclass(frozen=True)
class _ComponentFoldDistanceCache:
    fold_index: int
    component_index: int
    train_distance: object
    validation_train_distance: object
    prior_median: float | None = None


@dataclass(frozen=True)
class DistanceCache:
    folds: list[FoldDistanceCache]
    names: list[str]
    kernel_types: list[str]
    normalizations: list[str]
    pca_components: list
    pca_whiten: list[bool]
    estimated_nbytes: int
    available_memory_nbytes: int | None
    memory_budget_nbytes: int | None
    n_jobs: int
    kernel_products: tuple = ()
    linear_baseline: str | None = None
    task_coupling: float = 0.0
    target_readout: object = None
    source_blocks: tuple[int, ...] | None = None

    @property
    def n_components(self) -> int:
        return len(self.names)

    @property
    def nbytes(self) -> int:
        total = 0
        for fold in self.folds:
            total += sum(array_nbytes(distance) for distance in fold.train_distances)
            total += sum(
                array_nbytes(distance)
                for distance in fold.validation_train_distances
            )
        return total


def normalize_distance_backend(backend: str) -> str:
    return normalize_compute_backend(backend, name="distance backend")


def array_nbytes(array) -> int:
    nbytes = getattr(array, "nbytes", None)
    if nbytes is not None:
        return int(nbytes)

    if hasattr(array, "numel") and hasattr(array, "element_size"):
        return int(array.numel() * array.element_size())

    return int(np.asarray(array).nbytes)


def resolve_cache_pytorch_devices(
    *,
    distance_backend: str,
    pytorch_device: str | None,
    pytorch_devices,
    n_folds: int,
):
    if distance_backend != "pytorch":
        return None

    from composite_krr.backends.torch_runtime import require_torch, resolve_torch_devices

    torch = require_torch()
    return resolve_torch_devices(
        torch,
        pytorch_devices,
        fallback_device=pytorch_device,
        max_devices=n_folds,
    )


def pytorch_device_for_fold(resolved_devices, fold_index: int, fallback_device):
    if not resolved_devices:
        return fallback_device

    return resolved_devices[fold_index % len(resolved_devices)]


class _PredictionOnlyRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, y_pred: NDArray):
        self.y_pred = np.asarray(y_pred)

    def predict(self, X):
        return self.y_pred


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
        from composite_krr.cv_memory import estimate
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


def build_fold_distance_metadata(
    *,
    fold_id: int,
    train_idx: NDArray,
    validation_idx: NDArray,
    y: NDArray,
    target_transformer,
    dtype: np.dtype,
    baseline_block=None,
    target_readout=None,
    readout_X=None,
    readout_names=None,
) -> _FoldDistanceMetadata:
    readout = None
    training_target = y[train_idx]
    if target_readout is not None:
        from composite_krr.data.readout import FittedReadout
        readout = FittedReadout.fit(readout_X[train_idx], training_target, readout_names, target_readout)
        training_target = readout.transform(readout_X[train_idx], training_target)
    target_transformer_fold, y_train_transformed = fit_target_transformer(
        target_transformer,
        training_target,
    )
    # Paired smoothing is in original units, even for nonlinear target transforms.
    if target_readout is None and isinstance(target_transformer_fold, (Pipeline, BoundedYeoJohnsonTransformer)):
        target_transformer_fold.training_sd_ = np.std(training_target, axis=0).reshape(-1)
    baseline_validation = None
    if baseline_block is not None:
        fitted = fit_linear_baseline(baseline_block[train_idx], y_train_transformed)
        y_train_transformed = y_train_transformed - predict_linear_baseline(baseline_block[train_idx], fitted)
        baseline_validation = np.asarray(predict_linear_baseline(baseline_block[validation_idx], fitted), dtype=dtype)
    if readout is not None:
        from composite_krr.data.readout import ReadoutInverse
        scale, reference = readout.context(readout_X[validation_idx])
        target_transformer_fold = ReadoutInverse(target_transformer_fold, scale, reference, readout.record(),
                                                 np.std(y[train_idx], axis=0).reshape(-1))

    return _FoldDistanceMetadata(
        fold_id=fold_id,
        train_indices=train_idx,
        validation_indices=validation_idx,
        y_train_transformed=np.asarray(y_train_transformed, dtype=dtype),
        y_validation=np.asarray(y[validation_idx], dtype=dtype),
        target_transformer=target_transformer_fold,
        baseline_validation=baseline_validation,
    )


def build_component_fold_distance_cache(
    *,
    fold_index: int,
    component_index: int,
    train_idx: NDArray,
    validation_idx: NDArray,
    X_block: NDArray,
    normalization: str,
    pca_components,
    pca_whiten: bool,
    spec: KernelDistanceSpec,
    block_size: int,
    dtype: np.dtype,
    use_scipy_for_p1_p2: bool,
    distance_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    storage: str = "device",
) -> _ComponentFoldDistanceCache:
    preprocessing_started = perf_counter()
    preprocessor = make_data_preprocessor(
        normalization,
        pca_components=pca_components,
        pca_whiten=pca_whiten,
    )
    X_train = preprocessor.fit_transform(X_block[train_idx])
    X_validation = preprocessor.transform(X_block[validation_idx])
    prior_median = None
    mapping = FeatureMap(metric_of(spec.kernel_type)).fit(X_train)
    if mapping.metric not in ("l1", "l2"):
        X_train = mapping.transform(X_block[train_idx], X_train)
        X_validation = mapping.transform(X_block[validation_idx], X_validation)
    logger.debug("Preprocessing fold=%s component=%s seconds=%.9f", fold_index,
                component_index, perf_counter() - preprocessing_started)

    if normalize_distance_backend(distance_backend) == "pytorch":
        from composite_krr.cv_memory import enabled, validation_host
        from composite_krr.backends.packed_distances import direct_packed
        direct = storage == "device_packed" and enabled("tiled")
        build = direct_packed if direct else pairwise_self_lp_distance_pytorch
        train_distance = build(
            X_train,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            device=pytorch_device,
        )
        if storage == "device_packed" and not direct:
            from composite_krr.backends.packed_distances import pack_distances
            train_distance = pack_distances(train_distance)
        if enabled("fp64_prior"):
            from composite_krr.kernels.bandwidth import _positive_finite_median
            prior_median = _positive_finite_median(train_distance)
        if enabled("float32_storage"):
            from composite_krr.backends.torch_runtime import require_torch
            train_distance = train_distance.to(device=train_distance.device, dtype=require_torch().float32)
        if storage == "host":
            train_distance = train_distance.cpu()
        validation_train_distance = pairwise_cross_lp_distance_pytorch(
            X_validation,
            X_train,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            device=pytorch_device,
        )
        if enabled("float32_storage"):
            validation_train_distance = validation_train_distance.float()
        if enabled("stream_validation"):
            validation_train_distance = validation_host(validation_train_distance)
        elif storage == "host":
            validation_train_distance = validation_train_distance.cpu()
    else:
        train_distance = pairwise_self_lp_distance(
            X_train,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            use_scipy_for_p1_p2=use_scipy_for_p1_p2,
        )
        validation_train_distance = pairwise_cross_lp_distance(
            X_validation,
            X_train,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            use_scipy_for_p1_p2=use_scipy_for_p1_p2,
        )

    return _ComponentFoldDistanceCache(
        fold_index=fold_index,
        component_index=component_index,
        train_distance=train_distance,
        validation_train_distance=validation_train_distance, prior_median=prior_median,
    )


def assemble_fold_distance_caches(
    fold_metadata: list[_FoldDistanceMetadata],
    component_results: list[_ComponentFoldDistanceCache],
    *,
    n_components: int,
    storage: str = "device",
) -> list[FoldDistanceCache]:
    result_by_key = {
        (result.fold_index, result.component_index): result
        for result in component_results
    }

    folds = []
    for fold_index, metadata in enumerate(fold_metadata):
        train_distances = []
        validation_train_distances = []
        for component_index in range(n_components):
            try:
                result = result_by_key[(fold_index, component_index)]
            except KeyError as exc:
                raise RuntimeError(
                    "Missing distance cache result for "
                    f"fold {metadata.fold_id}, descriptor {component_index}."
                ) from exc

            train_distances.append(result.train_distance)
            validation_train_distances.append(result.validation_train_distance)

        folds.append(
            FoldDistanceCache(
                fold_id=metadata.fold_id,
                train_indices=metadata.train_indices,
                validation_indices=metadata.validation_indices,
                train_distances=train_distances,
                prior_medians=tuple(result_by_key[fold_index, k].prior_median for k in range(n_components)),
                validation_train_distances=validation_train_distances,
                y_train_transformed=metadata.y_train_transformed,
                y_validation=metadata.y_validation,
                target_transformer=metadata.target_transformer,
                baseline_validation=metadata.baseline_validation,
                storage=storage,
            )
        )

    return folds


def build_fold_distance_cache(
    *,
    fold_id: int,
    train_idx: NDArray,
    validation_idx: NDArray,
    X_blocks: list[NDArray],
    y: NDArray,
    specs: list[KernelDistanceSpec],
    normalizations: list[str],
    pca_components=None,
    pca_whiten=False,
    target_transformer=None,
    block_size: int,
    dtype: np.dtype,
    use_scipy_for_p1_p2: bool,
) -> FoldDistanceCache:
    pca_components = resolve_sequence(
        "pca_components",
        pca_components,
        len(X_blocks),
        None,
    )
    pca_whiten = resolve_sequence("pca_whiten", pca_whiten, len(X_blocks), False)

    metadata = build_fold_distance_metadata(
        fold_id=fold_id,
        train_idx=train_idx,
        validation_idx=validation_idx,
        y=y,
        target_transformer=target_transformer,
        dtype=dtype,
    )

    component_results = [
        build_component_fold_distance_cache(
            fold_index=0,
            component_index=component_index,
            train_idx=train_idx,
            validation_idx=validation_idx,
            X_block=X_block,
            normalization=normalization,
            pca_components=pca_component,
            pca_whiten=pca_whiten_block,
            spec=spec,
            block_size=block_size,
            dtype=dtype,
            use_scipy_for_p1_p2=use_scipy_for_p1_p2,
        )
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

    return assemble_fold_distance_caches(
        [metadata],
        component_results,
        n_components=len(X_blocks),
    )[0]


def estimate_distance_cache_nbytes(
    fold_indices: list[tuple[NDArray, NDArray]],
    *,
    n_components: int,
    dtype: np.dtype,
) -> int:
    bytes_per_value = np.dtype(dtype).itemsize
    total_values = 0

    for train_idx, validation_idx in fold_indices:
        n_train = len(train_idx)
        n_validation = len(validation_idx)
        total_values += n_components * (
            n_train * n_train + n_validation * n_train
        )

    return int(total_values * bytes_per_value)


def validate_distance_cache_memory(
    *,
    estimated_nbytes: int,
    available_memory_nbytes: int | None,
    memory_budget_nbytes: int | None,
    memory_fraction: float,
) -> None:
    if available_memory_nbytes is None or memory_budget_nbytes is None:
        logger.warning(
            "Could not determine available system memory; proceeding with "
            "distance cache estimate of %.2f MiB.",
            estimated_nbytes / (1024**2),
        )
        return

    if estimated_nbytes <= memory_budget_nbytes:
        return

    raise MemoryError(
        "Insufficient available memory for distance pre-caching. "
        f"Estimated cache size is {format_nbytes(estimated_nbytes)}, "
        f"available memory budget is {format_nbytes(memory_budget_nbytes)} "
        f"({memory_fraction:.0%} of currently available "
        f"{format_nbytes(available_memory_nbytes)}). "
        "Disable `KRR_USE_DISTANCE_CACHE`, reduce `N_SAMPLES`, reduce the "
        "number of descriptors/folds, lower `KRR_DISTANCE_CACHE_MEMORY_FRACTION`, "
        "or use `KRR_DISTANCE_CACHE_DTYPE = \"float32\"`."
    )


def resolve_cache_n_jobs(
    n_jobs: int | None,
    *,
    n_tasks: int | None = None,
    n_folds: int | None = None,
) -> int:
    if n_tasks is None:
        n_tasks = n_folds
    if n_tasks is None or n_tasks <= 0:
        raise ValueError("At least one task is required to build a distance cache.")

    if n_jobs is None:
        requested = effective_n_jobs(-1)
    else:
        requested = effective_n_jobs(n_jobs)

    return max(1, min(n_tasks, requested))


def available_memory_bytes() -> int | None:
    psutil_available = _available_memory_from_psutil()
    if psutil_available is not None:
        return psutil_available

    proc_available = _available_memory_from_proc_meminfo()
    if proc_available is not None:
        return proc_available

    sysconf_available = _available_memory_from_sysconf()
    if sysconf_available is not None:
        return sysconf_available

    if platform.system() == "Darwin":
        return _available_memory_from_vm_stat()

    return None


def _available_memory_from_psutil() -> int | None:
    try:
        import psutil
    except ImportError:
        return None

    try:
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def _available_memory_from_proc_meminfo() -> int | None:
    try:
        with open("/proc/meminfo") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except OSError:
        return None

    return None


def _available_memory_from_sysconf() -> int | None:
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None

    if pages <= 0 or page_size <= 0:
        return None

    return int(pages * page_size)


def _available_memory_from_vm_stat() -> int | None:
    try:
        result = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    page_size_match = re.search(r"page size of (\d+) bytes", result.stdout)
    if page_size_match is None:
        return None

    page_size = int(page_size_match.group(1))
    page_counts = {}
    for line in result.stdout.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", maxsplit=1)
        value = value.strip().rstrip(".").replace(",", "")
        if value.isdigit():
            page_counts[key.strip()] = int(value)

    available_pages = (
        page_counts.get("Pages free", 0)
        + page_counts.get("Pages inactive", 0)
        + page_counts.get("Pages speculative", 0)
        + page_counts.get("Pages purgeable", 0)
    )
    if available_pages <= 0:
        return None

    return int(available_pages * page_size)


def format_nbytes(nbytes: int) -> str:
    value = float(nbytes)
    for unit in ("bytes", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            if unit == "bytes":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024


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
    from composite_krr.backends.torch_scoring import score_fold_from_distances_pytorch as _impl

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
    from composite_krr.backends.torch_scoring import predict_fold_from_distances_pytorch as _impl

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
    from composite_krr.backends.torch_prediction import composite_kernel_from_distances_pytorch as _impl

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


def score_predictions(y_true, y_pred, scoring, *, target_transformer=None) -> float:
    # A power-transform inverse can be undefined for a candidate's predictions.
    # Keep that candidate ineligible without clipping its scientific predictions.
    if not np.isfinite(y_pred).all():
        return float("nan")
    from target_scoring import TransformedTargetScorer
    if isinstance(scoring, TransformedTargetScorer):
        return scoring.score_predictions(y_true, y_pred, target_transformer)
    y_true_aligned, y_pred_aligned = align_targets_for_scoring(y_true, y_pred)
    if isinstance(scoring, str):
        if scoring == "neg_mean_absolute_error" and np.isfinite(y_true_aligned).all():
            # Match sklearn's uniform average over outputs, including multi-target fits.
            per_target = np.mean(np.abs(y_pred_aligned - y_true_aligned), axis=0)
            return -float(np.mean(per_target))
        scorer = get_scorer(scoring)
    else:
        scorer = scoring

    estimator = _PredictionOnlyRegressor(y_pred_aligned)
    X_dummy = np.zeros((len(y_true_aligned), 1), dtype=float)
    return float(scorer(estimator, X_dummy, y_true_aligned))


def fit_target_transformer(transformer, y):
    y = as_target_matrix(y, dtype=float)
    if transformer is None:
        return None, y

    fitted = clone(transformer)
    y_transformed = fitted.fit_transform(y)
    return fitted, as_target_matrix(y_transformed, dtype=float)


def inverse_transform_target(transformer, y):
    y = as_target_matrix(y, dtype=float)
    if transformer is None:
        return y

    return as_target_matrix(transformer.inverse_transform(y), dtype=float)


def extract_regressor(estimator):
    return getattr(estimator, "regressor", estimator)


def extract_target_transformer(estimator):
    return getattr(estimator, "transformer", None)
