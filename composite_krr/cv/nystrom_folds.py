"""Prepare fold-specific landmark blocks and size the Nyström cache."""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from composite_krr.cv.resources import (
    array_nbytes,
    format_nbytes,
    normalize_distance_backend,
    validate_distance_cache_memory,
)
from composite_krr.cv.targets import fit_target_transformer
from composite_krr.data.preprocessing import make_data_preprocessor
from composite_krr.estimators.nystrom import select_landmark_indices
from composite_krr.kernels.functions import (
    pairwise_cross_lp_distance,
    pairwise_cross_lp_distance_pytorch,
    pairwise_self_lp_distance,
    pairwise_self_lp_distance_pytorch,
)


@dataclass(frozen=True)
class NystromFoldDistanceCache:
    fold_id: int
    train_indices: NDArray
    validation_indices: NDArray
    landmark_local_indices: NDArray
    train_landmark_distances: list[object]
    validation_landmark_distances: list[object]
    landmark_distances: list[object]
    y_train_transformed: object
    y_validation: NDArray
    target_transformer: object | None
    batch_size: int
    eigenvalue_floor: float
    task_kernel: NDArray | None = None

    @property
    def train_distances(self) -> list[object]:
        return self.train_landmark_distances

    @property
    def validation_train_distances(self) -> list[object]:
        return self.validation_landmark_distances


@dataclass(frozen=True)
class _NystromFoldMetadata:
    fold_id: int
    train_indices: NDArray
    validation_indices: NDArray
    landmark_local_indices: NDArray
    y_train_transformed: NDArray
    y_validation: NDArray
    target_transformer: object | None


@dataclass(frozen=True)
class _ComponentFoldNystromDistanceCache:
    fold_index: int
    component_index: int
    train_landmark_distance: object
    validation_landmark_distance: object
    landmark_distance: object


@dataclass(frozen=True)
class NystromDistanceCache:
    folds: list[NystromFoldDistanceCache]
    names: list[str]
    kernel_types: list[str]
    normalizations: list[str]
    pca_components: list
    pca_whiten: list[bool]
    n_landmarks: int
    landmark_selection: str
    batch_size: int
    eigenvalue_floor: float
    backend: str
    estimated_nbytes: int
    available_memory_nbytes: int | None
    memory_budget_nbytes: int | None
    n_jobs: int
    kernel_products: tuple = ()
    task_coupling: float = 0.0

    @property
    def n_components(self) -> int:
        return len(self.names)

    @property
    def nbytes(self) -> int:
        total = 0
        for fold in self.folds:
            total += sum(array_nbytes(distance) for distance in fold.train_landmark_distances)
            total += sum(
                array_nbytes(distance)
                for distance in fold.validation_landmark_distances
            )
            total += sum(array_nbytes(distance) for distance in fold.landmark_distances)
        return total


def is_nystrom_distance_cache(cache) -> bool:
    return isinstance(cache, NystromDistanceCache)


def is_nystrom_regressor(regressor) -> bool:
    return regressor.__class__.__name__ == "CompositeNystromKRREstimator"


def build_nystrom_fold_metadata(
    *,
    fold_id: int,
    train_idx: NDArray,
    validation_idx: NDArray,
    y: NDArray,
    target_transformer,
    dtype: np.dtype,
    n_landmarks: int,
    landmark_selection: str,
    random_state=None,
) -> _NystromFoldMetadata:
    target_transformer_fold, y_train_transformed = fit_target_transformer(
        target_transformer,
        y[train_idx],
    )
    landmark_local_indices = select_landmark_indices(
        len(train_idx),
        n_landmarks=n_landmarks,
        selection=landmark_selection,
        random_state=random_state,
    )

    return _NystromFoldMetadata(
        fold_id=fold_id,
        train_indices=train_idx,
        validation_indices=validation_idx,
        landmark_local_indices=landmark_local_indices,
        y_train_transformed=np.asarray(y_train_transformed, dtype=dtype),
        y_validation=np.asarray(y[validation_idx], dtype=dtype),
        target_transformer=target_transformer_fold,
    )


def build_component_fold_nystrom_distance_cache(
    *,
    fold_index: int,
    component_index: int,
    train_idx: NDArray,
    validation_idx: NDArray,
    landmark_local_indices: NDArray,
    X_block: NDArray,
    normalization: str,
    pca_components,
    pca_whiten: bool,
    spec,
    block_size: int,
    dtype: np.dtype,
    use_scipy_for_p1_p2: bool,
    distance_backend: str = "numpy",
    pytorch_device: str | None = "auto",
) -> _ComponentFoldNystromDistanceCache:
    preprocessor = make_data_preprocessor(
        normalization,
        pca_components=pca_components,
        pca_whiten=pca_whiten,
    )
    X_train = preprocessor.fit_transform(X_block[train_idx])
    X_validation = preprocessor.transform(X_block[validation_idx])
    X_landmarks = X_train[landmark_local_indices]

    if normalize_distance_backend(distance_backend) == "pytorch":
        device = None if pytorch_device is None else str(pytorch_device)
        train_landmark_distance = pairwise_cross_lp_distance_pytorch(
            X_train,
            X_landmarks,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            device=device,
        )
        validation_landmark_distance = pairwise_cross_lp_distance_pytorch(
            X_validation,
            X_landmarks,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            device=device,
        )
        landmark_distance = pairwise_self_lp_distance_pytorch(
            X_landmarks,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            device=device,
        )
    else:
        train_landmark_distance = pairwise_cross_lp_distance(
            X_train,
            X_landmarks,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            use_scipy_for_p1_p2=use_scipy_for_p1_p2,
        )
        validation_landmark_distance = pairwise_cross_lp_distance(
            X_validation,
            X_landmarks,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            use_scipy_for_p1_p2=use_scipy_for_p1_p2,
        )
        landmark_distance = pairwise_self_lp_distance(
            X_landmarks,
            p=spec.p,
            squared=spec.squared,
            block_size=block_size,
            dtype=dtype,
            use_scipy_for_p1_p2=use_scipy_for_p1_p2,
        )

    return _ComponentFoldNystromDistanceCache(
        fold_index=fold_index,
        component_index=component_index,
        train_landmark_distance=train_landmark_distance,
        validation_landmark_distance=validation_landmark_distance,
        landmark_distance=landmark_distance,
    )


def assemble_nystrom_distance_caches(
    fold_metadata: list[_NystromFoldMetadata],
    component_results: list[_ComponentFoldNystromDistanceCache],
    *,
    n_components: int,
    batch_size: int,
    eigenvalue_floor: float,
) -> list[NystromFoldDistanceCache]:
    result_by_key = {
        (result.fold_index, result.component_index): result
        for result in component_results
    }

    folds = []
    for fold_index, metadata in enumerate(fold_metadata):
        train_landmark_distances = []
        validation_landmark_distances = []
        landmark_distances = []
        for component_index in range(n_components):
            try:
                result = result_by_key[(fold_index, component_index)]
            except KeyError as exc:
                raise RuntimeError(
                    "Missing Nyström distance cache result for "
                    f"fold {metadata.fold_id}, descriptor {component_index}."
                ) from exc

            train_landmark_distances.append(result.train_landmark_distance)
            validation_landmark_distances.append(result.validation_landmark_distance)
            landmark_distances.append(result.landmark_distance)

        folds.append(
            NystromFoldDistanceCache(
                fold_id=metadata.fold_id,
                train_indices=metadata.train_indices,
                validation_indices=metadata.validation_indices,
                landmark_local_indices=metadata.landmark_local_indices,
                train_landmark_distances=train_landmark_distances,
                validation_landmark_distances=validation_landmark_distances,
                landmark_distances=landmark_distances,
                y_train_transformed=metadata.y_train_transformed,
                y_validation=metadata.y_validation,
                target_transformer=metadata.target_transformer,
                batch_size=batch_size,
                eigenvalue_floor=eigenvalue_floor,
            )
        )
    return folds


def estimate_nystrom_cache_nbytes(
    fold_metadata: list[_NystromFoldMetadata],
    *,
    n_components: int,
    dtype: np.dtype,
) -> int:
    bytes_per_value = np.dtype(dtype).itemsize
    total_values = 0
    for metadata in fold_metadata:
        n_train = len(metadata.train_indices)
        n_validation = len(metadata.validation_indices)
        n_landmarks = len(metadata.landmark_local_indices)
        total_values += n_components * (
            n_train * n_landmarks
            + n_validation * n_landmarks
            + n_landmarks * n_landmarks
        )
    return int(total_values * bytes_per_value)


def validate_nystrom_cache_memory(
    *,
    estimated_nbytes: int,
    available_memory_nbytes: int | None,
    memory_budget_nbytes: int | None,
    memory_fraction: float,
) -> None:
    try:
        validate_distance_cache_memory(
            estimated_nbytes=estimated_nbytes,
            available_memory_nbytes=available_memory_nbytes,
            memory_budget_nbytes=memory_budget_nbytes,
            memory_fraction=memory_fraction,
        )
    except MemoryError as exc:
        raise MemoryError(
            "Insufficient available memory for Nyström landmark pre-caching. "
            f"Estimated cache size is {format_nbytes(estimated_nbytes)}. "
            "Reduce `KRR_NYSTROM_N_LANDMARKS`, reduce descriptors/folds, lower "
            "`KRR_DISTANCE_CACHE_MEMORY_FRACTION`, or use float32."
        ) from exc


def _batch_slices(n_samples: int, batch_size: int):
    for start in range(0, n_samples, batch_size):
        yield start, min(start + batch_size, n_samples)
