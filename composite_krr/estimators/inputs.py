"""Block-matrix, hyperparameter and backend conventions shared by fitting and CV."""
import numpy as np
from numpy.typing import NDArray

from composite_krr.kernels.mixing import kernel_term_count, validate_kernel_parameters


def normalize_compute_backend(backend: str, *, name: str) -> str:
    backend = str(backend).lower()
    if backend in {"numpy", "np", "cpu"}:
        return "numpy"
    if backend in {"pytorch", "torch", "gpu", "cuda", "rocm"}:
        return "pytorch"
    raise ValueError(
        f'{name} must be "numpy" or "pytorch", '
        f"got {backend!r}."
    )


def unpack_sample_matrix(X, dtype: np.dtype | type | str = np.float64) -> list[NDArray]:
    X = np.asarray(X, dtype=object)
    dtype = np.dtype(dtype)
    if X.ndim != 2:
        raise ValueError(
            "Expected X with shape (n_samples, n_descriptors), "
            f"got {X.shape}."
        )
    if X.shape[0] == 0:
        raise ValueError("X must contain at least one sample.")
    if X.shape[1] == 0:
        raise ValueError("X must contain at least one descriptor block.")

    blocks = []
    for block_id in range(X.shape[1]):
        block = np.stack(X[:, block_id]).astype(dtype, copy=False)
        blocks.append(block.reshape(X.shape[0], -1))

    return blocks


def resolve_kernel_hyperparameters(regressor, *, n_components: int):
    alpha = float(regressor.alpha)
    gammas = resolve_sequence("gammas", regressor.gammas, n_components, 1.0)
    weights = resolve_sequence("kernel_weights", regressor.kernel_weights, kernel_term_count(regressor, n_components), 1.0)

    validate_kernel_parameters(gammas, weights, n_components, getattr(regressor, "kernel_products", None))
    gammas = list(np.asarray(gammas, dtype=float))
    weights = np.asarray(weights, dtype=float)
    if getattr(regressor, "normalize_kernel_weights", False):
        weight_sum = weights.sum()
        if weight_sum <= 0 or not np.isfinite(weight_sum):
            raise ValueError("Cannot normalize kernel weights with non-positive sum.")
        weights = weights / weight_sum

    return alpha, gammas, list(weights)


def resolve_sequence(name, values, n_components, default):
    if values is None:
        if name == "names":
            return [f"{default}{i}" for i in range(n_components)]
        return [default] * n_components

    if isinstance(values, str):
        values = [values] * n_components
    elif np.isscalar(values):
        values = [values] * n_components
    else:
        values = list(values)

    if len(values) != n_components:
        raise ValueError(f"{name} must have length {n_components}, got {len(values)}.")

    return values


def validate_candidate_arrays(
    alphas,
    gammas,
    weights,
    *,
    n_components: int,
    n_terms: int | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Normalize a batch of candidates, including optional kernel product terms."""
    alphas = np.asarray(alphas, dtype=float).reshape(-1)
    gammas = np.asarray(gammas, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if gammas.ndim == 1 and alphas.shape[0] == 1:
        gammas = gammas.reshape(1, -1)
    if weights.ndim == 1 and alphas.shape[0] == 1:
        weights = weights.reshape(1, -1)

    expected_shape = (alphas.shape[0], n_components)
    if gammas.shape != expected_shape:
        raise ValueError(f"gammas must have shape {expected_shape}, got {gammas.shape}.")
    expected_shape = (alphas.shape[0], n_components if n_terms is None else n_terms)
    if weights.shape != expected_shape:
        raise ValueError(f"weights must have shape {expected_shape}, got {weights.shape}.")

    if not np.all(np.isfinite(alphas)) or np.any(alphas <= 0):
        raise ValueError("alphas must be finite and positive.")
    for name, array in (("gammas", gammas), ("weights", weights)):
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            raise ValueError(f"{name} must be finite and non-negative.")
    return alphas, gammas, weights


def prepare_blocks(X_blocks, components, *, dtype, n_samples=None) -> list[NDArray]:
    """Check the common sample axis before flattening each block for exact KRR."""
    if X_blocks is None:
        raise ValueError("X_blocks must be a sequence of descriptor blocks.")

    X_blocks = list(X_blocks)
    if len(X_blocks) != len(components):
        raise ValueError(
            f"Expected {len(components)} descriptor blocks, "
            f"got {len(X_blocks)}."
        )
    if not X_blocks:
        raise ValueError("At least one descriptor block is required.")

    prepared_blocks = []
    expected_n_samples = n_samples

    for component, X in zip(components, X_blocks):
        X = np.asarray(X, dtype=dtype)
        if X.ndim == 0:
            raise ValueError(
                f"Descriptor block {component.name} must have a sample axis."
            )

        if expected_n_samples is None:
            expected_n_samples = X.shape[0]
        elif X.shape[0] != expected_n_samples:
            raise ValueError(
                f"Descriptor block {component.name} has {X.shape[0]} samples, "
                f"but expected {expected_n_samples}."
            )

        prepared_blocks.append(X.reshape(X.shape[0], -1))

    return prepared_blocks
