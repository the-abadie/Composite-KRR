"""Map complete estimator parameters between CV stages and final refits."""
import numpy as np
from sklearn.base import clone

from composite_krr.cv.targets import extract_regressor
from composite_krr.estimators.inputs import resolve_kernel_hyperparameters


def _branch_seed(seed, index):
    if not index or seed is None:
        return seed
    return int(np.random.SeedSequence([seed, 0xADE, index]).generate_state(1)[0])


def _clone_with_params(estimator, *, prefix: str, **params):
    fixed_params = {
        f"{prefix}{name}": value
        for name, value in params.items()
        if value is not None
    }
    cloned = clone(estimator)
    if fixed_params:
        cloned.set_params(**fixed_params)
    return cloned


def _complete_prefixed_params_from_estimator(
    estimator,
    *,
    prefix: str,
    n_components: int,
) -> dict:
    params = _complete_unprefixed_params_from_estimator(
        estimator,
        n_components=n_components,
    )
    return {f"{prefix}{name}": value for name, value in params.items()}


def _complete_prefixed_params_from_search(
    search,
    *,
    prefix: str,
    n_components: int,
) -> dict:
    params = _complete_unprefixed_params_from_search(
        search,
        n_components=n_components,
    )
    return {f"{prefix}{name}": value for name, value in params.items()}


def _complete_unprefixed_params_from_search(search, *, n_components: int) -> dict:
    best_estimator = getattr(search, "best_estimator_", None)
    if best_estimator is not None:
        return _complete_unprefixed_params_from_estimator(
            best_estimator,
            n_components=n_components,
        )

    if not hasattr(search, "estimator") or not hasattr(search, "best_params_"):
        raise AttributeError(
            "Search stage must expose either `best_estimator_` or both "
            "`estimator` and `best_params_`."
        )

    candidate = clone(search.estimator)
    if search.best_params_:
        candidate.set_params(**search.best_params_)
    return _complete_unprefixed_params_from_estimator(
        candidate,
        n_components=n_components,
    )


def _complete_unprefixed_params_from_estimator(estimator, *, n_components: int) -> dict:
    regressor = extract_regressor(estimator)
    alpha, gammas, weights = resolve_kernel_hyperparameters(
        regressor,
        n_components=n_components,
    )
    return {
        "alpha": float(alpha),
        "gammas": [float(value) for value in np.asarray(gammas, dtype=float)],
        "kernel_weights": [
            float(value)
            for value in np.asarray(weights, dtype=float)
        ],
    }
