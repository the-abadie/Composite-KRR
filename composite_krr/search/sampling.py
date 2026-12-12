"""Random sampling distributions and bounds for local refinement."""
import numpy as np
from scipy.stats import loguniform
from sklearn.utils import check_random_state

from composite_krr.kernels.bandwidth import (
    _as_component_bounds,
    _validate_log_bounds,
)


class LogUniformListBounds:
    def __init__(self, bounds: list[tuple[float, float]]):
        if not bounds:
            raise ValueError("bounds must contain at least one component.")
        for low, high in bounds:
            if low <= 0 or high <= low:
                raise ValueError(
                    "Expected 0 < low < high for log-uniform bounds, "
                    f"got {(low, high)}."
                )

        self.bounds = [(float(low), float(high)) for low, high in bounds]

    def rvs(self, random_state=None):
        rng = check_random_state(random_state)
        return [
            float(loguniform(low, high).rvs(random_state=rng))
            for low, high in self.bounds
        ]


class SimplexWeightDistribution:
    def __init__(
        self,
        size: int,
        *,
        center: list[float] | np.ndarray | None = None,
        concentration: float | None = None,
        min_alpha: float = 1e-3,
    ):
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}.")

        self.size = size
        if center is None:
            alpha = np.ones(size, dtype=float)
        else:
            center = _normalize_weights(center, size=size)
            if concentration is None or concentration <= 0:
                raise ValueError(
                    "concentration must be positive when center is provided."
                )
            alpha = center * float(concentration)

        self.alpha = np.maximum(alpha, min_alpha)

    def rvs(self, random_state=None):
        rng = check_random_state(random_state)
        return rng.dirichlet(self.alpha).tolist()


def make_param_distributions(
    n_components: int,
    *,
    alpha_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float] | list[tuple[float, float]],
    kernel_weight_bounds: tuple[float, float] = (0.0, 1.0),
    prefix: str = "",
    include_alpha: bool = True,
    include_gammas: bool = True,
    include_kernel_weights: bool = True,
    kernel_weight_distribution=None,
    n_terms: int | None = None,
) -> dict:
    if n_components <= 0:
        raise ValueError(f"n_components must be positive, got {n_components}.")

    n_terms = n_components if n_terms is None else n_terms
    param_distributions = {}
    if include_alpha:
        param_distributions[f"{prefix}alpha"] = loguniform(*alpha_bounds)
    if include_gammas:
        param_distributions[f"{prefix}gammas"] = LogUniformListBounds(
            _as_component_bounds(gamma_bounds, n_components)
        )
    if include_kernel_weights and n_terms > 1:
        _validate_kernel_weight_bounds(kernel_weight_bounds)
        param_distributions[f"{prefix}kernel_weights"] = (
            kernel_weight_distribution
            if kernel_weight_distribution is not None
            else SimplexWeightDistribution(n_terms)
        )

    return param_distributions


def _top_k_log_bounds(
    params: list[dict],
    value_getter,
    *,
    legal_bounds: tuple[float, float],
    padding_decades: float,
) -> tuple[float, float]:
    low, high = _validate_log_bounds("legal_bounds", legal_bounds)
    values = np.asarray([value_getter(param) for param in params], dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return low, high
    if padding_decades <= 0:
        raise ValueError(
            f"padding_decades must be positive, got {padding_decades}."
        )

    log_values = np.log10(values)
    new_low = max(low, 10.0 ** (float(np.min(log_values)) - padding_decades))
    new_high = min(high, 10.0 ** (float(np.max(log_values)) + padding_decades))
    if new_high <= new_low:
        return low, high

    return new_low, new_high


def _top_candidate_params(
    search,
    *,
    fraction: float,
    min_candidates: int,
) -> list[dict]:
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}.")
    if min_candidates <= 0:
        raise ValueError(f"min_candidates must be positive, got {min_candidates}.")

    scores = np.asarray(search.cv_results_["mean_test_score"], dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(scores))
    if finite_indices.size == 0:
        return [dict(search.best_params_)]

    n_top = min(
        finite_indices.size,
        max(min_candidates, int(np.ceil(finite_indices.size * fraction))),
    )
    ordered = finite_indices[np.argsort(scores[finite_indices])]
    top_indices = ordered[-n_top:]
    return [dict(search.cv_results_["params"][index]) for index in top_indices]


def _average_kernel_weights(
    params: list[dict],
    *,
    key: str,
    n_components: int,
) -> np.ndarray:
    weights = []
    for param in params:
        if key in param:
            weights.append(_normalize_weights(param[key], size=n_components))

    if not weights:
        return _uniform_weights(n_components)

    return _normalize_weights(np.mean(weights, axis=0), size=n_components)


def _validate_kernel_weight_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = bounds
    low = float(low)
    high = float(high)
    if low < 0 or high <= low:
        raise ValueError(
            "Expected 0 <= low < high for kernel_weight_bounds, "
            f"got {bounds}."
        )

    return low, high


def _normalize_weights(
    weights,
    *,
    size: int,
    min_value: float = 1e-12,
) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (size,):
        raise ValueError(f"Expected {size} weights, got shape {weights.shape}.")
    weights = np.maximum(weights, min_value)
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0 or not np.isfinite(weight_sum):
        return _uniform_weights(size)

    return weights / weight_sum


def _uniform_weights(size: int) -> np.ndarray:
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}.")
    return np.full(size, 1.0 / size, dtype=float)
