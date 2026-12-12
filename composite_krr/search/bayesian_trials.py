"""Translate Optuna trial parameters, bounds and logits."""
import numpy as np

from composite_krr.search.sampling import (
    _normalize_weights,
    _validate_kernel_weight_bounds,
)


def _suggest_bayesian_params(
    trial,
    *,
    n_components: int,
    n_terms: int | None = None,
    alpha_bounds: tuple[float, float],
    gamma_bounds: list[tuple[float, float]],
    kernel_weight_bounds: tuple[float, float],
    kernel_weight_center,
    kernel_weight_logit_radius: float,
) -> dict:
    n_terms = n_components if n_terms is None else n_terms
    params = {
        "alpha": trial.suggest_float(
            "alpha", alpha_bounds[0], alpha_bounds[1], log=True
        ),
        "gammas": [
            trial.suggest_float(
                f"gamma_{i}", gamma_bounds[i][0], gamma_bounds[i][1], log=True
            )
            for i in range(n_components)
        ],
    }

    if n_terms == 1:
        params["kernel_weights"] = [1.0]
    else:
        _validate_kernel_weight_bounds(kernel_weight_bounds)
        center_logits = _center_logits(kernel_weight_center, size=n_terms)
        logits = [
            trial.suggest_float(
                f"kernel_weight_logit_{i}",
                center_logits[i] - kernel_weight_logit_radius,
                center_logits[i] + kernel_weight_logit_radius,
            )
            for i in range(n_terms)
        ]
        params["kernel_weights"] = _softmax(logits).tolist()

    return params


def _params_from_bayesian_trial(
    trial_params: dict,
    *,
    n_components: int,
    n_terms: int | None = None,
    kernel_weight_center=None,
) -> dict:
    n_terms = n_components if n_terms is None else n_terms
    params = {
        "alpha": trial_params["alpha"],
        "gammas": [trial_params[f"gamma_{i}"] for i in range(n_components)],
    }

    if n_terms == 1:
        params["kernel_weights"] = [1.0]
    elif all(f"kernel_weight_logit_{i}" in trial_params for i in range(n_terms)):
        logits = [trial_params[f"kernel_weight_logit_{i}"] for i in range(n_terms)]
        params["kernel_weights"] = _softmax(logits).tolist()
    else:
        params["kernel_weights"] = [
            trial_params[f"kernel_weight_{i}"] for i in range(n_terms)
        ]

    return params


def _enqueue_initial_bayesian_trial(
    study,
    params: dict,
    *,
    n_components: int,
    n_terms: int | None = None,
    kernel_weight_center=None,
    kernel_weight_logit_radius=None,
) -> None:
    n_terms = n_components if n_terms is None else n_terms
    trial_params = {
        "alpha": params["alpha"],
        **{f"gamma_{i}": params["gammas"][i] for i in range(n_components)},
    }

    if n_terms > 1:
        logits = _center_logits(params["kernel_weights"], size=n_terms)
        if kernel_weight_center is not None and kernel_weight_logit_radius is not None:
            center=_center_logits(kernel_weight_center,size=n_terms)
            if not np.allclose(logits,center,rtol=0.,atol=1e-12):
                weights=np.asarray(params['kernel_weights'],dtype=float)
                if np.any(weights<=0):
                    raise ValueError('A fixed-box incumbent must have positive representable weights.')
                logits=np.log(weights);logits-=logits.mean()
                low=float(np.max(center-kernel_weight_logit_radius-logits))
                high=float(np.min(center+kernel_weight_logit_radius-logits))
                if low>high:
                    raise ValueError('Initial kernel weights cannot be represented in the fixed logit box.')
                logits+=min(max(0.,low),high)
        trial_params.update(
            {
                f"kernel_weight_logit_{i}": logits[i]
                for i in range(n_terms)
            }
        )

    study.enqueue_trial(trial_params)


def _unprefix_params(params: dict, prefix: str) -> dict:
    if not prefix:
        return dict(params)

    return {
        key.removeprefix(prefix): value
        for key, value in params.items()
        if key.startswith(prefix)
    }


def _prefix_params(params: dict, prefix: str) -> dict:
    return {f"{prefix}{key}": value for key, value in params.items()}


def _as_component_bounds(
    bounds: tuple[float, float] | list[tuple[float, float]],
    n_components: int,
) -> list[tuple[float, float]]:
    if _looks_like_single_bounds(bounds):
        low, high = bounds
        return [_validate_log_bounds("gamma_bounds", (low, high))] * n_components

    component_bounds = list(bounds)
    if len(component_bounds) != n_components:
        raise ValueError(
            f"Expected {n_components} component gamma bounds, "
            f"got {len(component_bounds)}."
        )

    return [
        _validate_log_bounds("gamma_bounds", tuple(component_bounds[index]))
        for index in range(n_components)
    ]


def _looks_like_single_bounds(bounds) -> bool:
    if len(bounds) != 2:
        return False
    return np.isscalar(bounds[0]) and np.isscalar(bounds[1])


def _center_logits(weights, *, size: int) -> np.ndarray:
    if weights is None:
        return np.zeros(size, dtype=float)

    weights = _normalize_weights(weights, size=size)
    logits = np.log(weights)
    return logits - np.mean(logits)


def _softmax(logits) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    logits = logits - np.max(logits)
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits)


def _validate_log_bounds(name: str, bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = bounds
    low = float(low)
    high = float(high)
    if low <= 0 or high <= low:
        raise ValueError(f"Expected 0 < low < high for {name}, got {bounds}.")

    return low, high
