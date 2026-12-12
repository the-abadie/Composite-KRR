"""Validate host memory, select workers and assign devices to folds."""
import logging
import os
import platform
import re
import subprocess

import numpy as np
from joblib import effective_n_jobs
from numpy.typing import NDArray

from composite_krr.estimators.inputs import (
    normalize_compute_backend,
)

logger = logging.getLogger("kernel-cache")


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

    from composite_krr.backends.torch_runtime import (
        require_torch,
        resolve_torch_devices,
    )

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
