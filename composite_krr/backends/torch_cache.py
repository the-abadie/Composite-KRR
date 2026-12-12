"""Convert host fold caches and manage per-device warmup."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from numpy.typing import NDArray

from composite_krr.backends.packed_distances import PackedDistances
from composite_krr.backends.torch_runtime import (
    as_torch_tensor,
    require_torch,
    resolve_torch_devices,
    resolve_torch_dtype,
)
from composite_krr.data.target_arrays import as_target_matrix
from kernel_cache import (
    DistanceCache,
    FoldDistanceCache,
)

_torch_cuda_warmup_lock = threading.Lock()


_torch_cuda_warmed_devices: set[str] = set()


@dataclass(frozen=True)
class TorchFoldDistanceCache:
    fold_id: int
    train_distances: list[Any]
    validation_train_distances: list[Any]
    y_train_transformed: Any
    y_validation: NDArray
    y_validation_torch: Any
    target_transformer: object | None
    baseline_validation: Any = None
    task_kernel: NDArray | None = None
    prior_medians: tuple = ()


@dataclass(frozen=True)
class TorchDistanceCache:
    folds: list[TorchFoldDistanceCache]
    names: list[str]
    kernel_types: list[str]
    normalizations: list[str]
    pca_components: list
    pca_whiten: list[bool]
    device: Any
    dtype: Any
    kernel_products: tuple = ()
    linear_baseline: str | None = None
    task_coupling: float = 0.0
    target_readout: object = None

    @property
    def n_components(self) -> int:
        return len(self.names)


def distance_cache_to_pytorch(
    cache: DistanceCache,
    *,
    device: str | None = "auto",
    devices=None,
    dtype=None,
) -> TorchDistanceCache:
    torch = require_torch()
    resolved_devices = resolve_torch_devices(
        torch,
        devices,
        fallback_device=device,
        max_devices=len(cache.folds),
    )
    resolved_dtype = resolve_torch_dtype(
        torch,
        cache.folds[0].train_distances[0].dtype if dtype is None else dtype,
    )

    folds = [
        _fold_distance_cache_to_pytorch(
            fold,
            device=resolved_devices[fold_index % len(resolved_devices)],
            dtype=resolved_dtype,
            torch=torch,
        )
        for fold_index, fold in enumerate(cache.folds)
    ]

    return TorchDistanceCache(
        folds=folds,
        names=list(cache.names),
        kernel_products=cache.kernel_products,
        linear_baseline=cache.linear_baseline,
        target_readout=cache.target_readout,
        task_coupling=cache.task_coupling,
        kernel_types=list(cache.kernel_types),
        normalizations=list(cache.normalizations),
        pca_components=list(cache.pca_components),
        pca_whiten=list(cache.pca_whiten),
        device=resolved_devices[0],
        dtype=resolved_dtype,
    )


def _fold_distance_cache_to_pytorch(
    fold: FoldDistanceCache,
    *,
    device,
    dtype,
    torch,
) -> TorchFoldDistanceCache:
    y_validation = as_target_matrix(fold.y_validation, dtype=float)
    from composite_krr.cv_memory import enabled
    distance_device = "cpu" if fold.storage == "host" else device
    stored_dtype = torch.float32 if enabled("float32_storage") else dtype
    return TorchFoldDistanceCache(
        fold_id=fold.fold_id, prior_medians=fold.prior_medians,
        train_distances=[
            distance.to(device=distance_device, dtype=stored_dtype) if isinstance(distance, PackedDistances)
            else as_torch_tensor(
                distance,
                torch=torch,
                device=distance_device,
                dtype=stored_dtype,
            )
            for distance in fold.train_distances
        ],
        validation_train_distances=[
            as_torch_tensor(
                distance,
                torch=torch,
                device="cpu" if enabled("stream_validation") else distance_device,
                dtype=stored_dtype,
            )
            for distance in fold.validation_train_distances
        ],
        y_train_transformed=as_torch_tensor(
            fold.y_train_transformed,
            torch=torch,
            device=device,
            dtype=dtype,
        ),
        y_validation=y_validation,
        task_kernel=fold.task_kernel,
        y_validation_torch=as_torch_tensor(
            y_validation,
            torch=torch,
            device=device,
            dtype=dtype,
        ),
        target_transformer=fold.target_transformer,
        baseline_validation=None if fold.baseline_validation is None else as_torch_tensor(
            fold.baseline_validation, torch=torch, device=device, dtype=dtype),
    )


def _torch_cache_has_multiple_devices(cache: TorchDistanceCache) -> bool:
    return _torch_cache_device_count(cache) > 1


def _torch_cache_device_count(cache: TorchDistanceCache) -> int:
    return len(_torch_cache_devices(cache))


def _torch_cache_devices(cache: TorchDistanceCache) -> set[str]:
    return {
        str(fold.y_train_transformed.device)
        for fold in cache.folds
    }


def _warm_up_torch_cache_devices(cache: TorchDistanceCache) -> None:
    torch = require_torch()
    devices = {
        fold.y_train_transformed.device
        for fold in cache.folds
        if getattr(fold.y_train_transformed.device, "type", None) == "cuda"
    }
    if not devices:
        return

    with _torch_cuda_warmup_lock:
        for device in devices:
            key = str(device)
            if key in _torch_cuda_warmed_devices:
                continue

            torch.cuda.set_device(device)
            with torch.no_grad():
                eye = torch.eye(1, dtype=cache.dtype, device=device).reshape(1, 1, 1)
                rhs = torch.ones((1, 1, 1), dtype=cache.dtype, device=device)
                factor, _ = torch.linalg.cholesky_ex(
                    eye,
                    upper=False,
                    check_errors=True,
                )
                _ = torch.cholesky_solve(rhs, factor, upper=False)
                _ = torch.bmm(eye, rhs)
            torch.cuda.synchronize(device)
            _torch_cuda_warmed_devices.add(key)


def _ensure_torch_fold(
    fold: FoldDistanceCache | TorchFoldDistanceCache,
    *,
    device: str | None,
    dtype,
) -> TorchFoldDistanceCache:
    if isinstance(fold, TorchFoldDistanceCache):
        return fold

    torch_cache = distance_cache_to_pytorch(
        DistanceCache(
            folds=[fold],
            names=[str(index) for index in range(len(fold.train_distances))],
            kernel_types=["rbf"] * len(fold.train_distances),
            normalizations=["none"] * len(fold.train_distances),
            pca_components=[None] * len(fold.train_distances),
            pca_whiten=[False] * len(fold.train_distances),
            estimated_nbytes=0,
            available_memory_nbytes=None,
            memory_budget_nbytes=None,
            n_jobs=1,
        ),
        device=device,
        dtype=dtype,
    )
    return torch_cache.folds[0]
