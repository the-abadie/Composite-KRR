"""Coordinate search over exact kernel assignments."""
from dataclasses import replace

import numpy as np

from composite_krr.bandwidth import _gamma_centers_from_distance_cache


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


def search_block(cache, index, params, score, bounds, center, options, *, prefix, fit, build):
    """Compare all families to the same incumbent, sharing distances by metric."""
    initial = cache.kernel_types[index]
    gammas = params[prefix + "gammas"]
    best = cache, params, score
    stages = []
    other_cache = None
    for family in options:
        if family == initial:
            continue
        if (family == "laplacian") == (initial == "laplacian"):
            source, trial_center = cache, center
        else:
            if other_cache is None:
                alternate = build(index, family)
                other_center, = _gamma_centers_from_distance_cache(alternate, [bounds])
                other_cache = replace_component(cache, alternate, index)
            source, trial_center = other_cache, other_center
        types = list(cache.kernel_types)
        types[index] = family
        trial_cache = replace(source, kernel_types=types)
        equivalent = gammas[index] * trial_center / center
        candidates = []
        for factor in (0.5, 1.0, 2.0):
            gamma = float(np.clip(factor * equivalent, *bounds))
            trial_gammas = [*gammas[:index], gamma, *gammas[index + 1:]]
            trial = params | {prefix + "gammas": trial_gammas, prefix + "kernel_types": types}
            candidates.append({key: [value] for key, value in trial.items()})
        stage = fit(cache.names[index], trial_cache, candidates)
        stages.append(stage)
        if stage.best_score_ > best[2]:
            winner = {key: value for key, value in stage.best_params_.items()
                      if key != prefix + "kernel_types"}
            best = trial_cache, winner, stage.best_score_
    return *best, stages
