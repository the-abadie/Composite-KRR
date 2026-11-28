"""Coordinate search over exact Gaussian/Laplacian kernel assignments."""
from dataclasses import replace

import numpy as np

from composite_krr.bandwidth import _gamma_centers_from_distance_cache


def alternate_families(families):
    opposite = {"rbf": "laplacian", "laplacian": "rbf"}
    if any(family not in opposite for family in families):
        raise ValueError("Kernel-family CV requires Gaussian or Laplacian descriptors.")
    return [opposite[family] for family in families]


def replace_component(cache, alternate, index):
    """Select the other metric for one block without copying distance arrays."""
    def updated(items, value):
        return [*items[:index], value, *items[index + 1:]]

    folds = [
        replace(fold,
                train_distances=updated(fold.train_distances, other.train_distances[0]),
                validation_train_distances=updated(fold.validation_train_distances,
                                                   other.validation_train_distances[0]))
        for fold, other in zip(cache.folds, alternate.folds, strict=True)
    ]
    return replace(cache, folds=folds,
                   kernel_types=updated(cache.kernel_types, alternate.kernel_types[0]))


def try_family_flip(cache, alternate, index, params, score, bounds, original_center, *, prefix, fit):
    """Test the opposite family at three bandwidths, keeping a strict improvement."""
    other_center, = _gamma_centers_from_distance_cache(alternate, [bounds])
    trial_cache = replace_component(cache, alternate, index)
    gammas = params[prefix + "gammas"]
    equivalent = gammas[index] * other_center / original_center
    candidates = []
    for factor in (0.5, 1.0, 2.0):
        gamma = float(np.clip(factor * equivalent, *bounds))
        trial_gammas = [*gammas[:index], gamma, *gammas[index + 1:]]
        candidates.append({key: [value] for key, value in
                           (params | {prefix + "gammas": trial_gammas,
                                      prefix + "kernel_types": trial_cache.kernel_types}).items()})
    stage = fit(cache.names[index], trial_cache, candidates)
    if stage.best_score_ > score:
        params = {key: value for key, value in stage.best_params_.items()
                  if key != prefix + "kernel_types"}
        return trial_cache, params, stage.best_score_, stage
    return cache, params, score, stage
