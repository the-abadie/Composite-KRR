"""Hyperparameter and backend conventions shared by fitting and CV."""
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
