"""Fit each fold on its training rows and construct exact distance blocks."""
import logging
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from composite_krr.cv.resources import array_nbytes, normalize_distance_backend
from composite_krr.cv.targets import fit_target_transformer
from composite_krr.data.preprocessing import (
    BoundedYeoJohnsonTransformer,
    make_data_preprocessor,
)
from composite_krr.estimators.baseline import (
    fit_linear_baseline,
    predict_linear_baseline,
)
from composite_krr.estimators.inputs import (
    resolve_sequence,
)
from composite_krr.kernels.functions import (
    KernelDistanceSpec,
    pairwise_cross_lp_distance,
    pairwise_cross_lp_distance_pytorch,
    pairwise_self_lp_distance,
    pairwise_self_lp_distance_pytorch,
)
from composite_krr.kernels.metrics import FeatureMap, metric_of

logger = logging.getLogger("kernel-cache")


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
        from composite_krr.backends.packed_distances import direct_packed
        from composite_krr.cv.memory import enabled, validation_host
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
