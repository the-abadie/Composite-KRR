"""Coordinate search over exact kernel assignments."""
from dataclasses import replace

import numpy as np

from composite_krr.kernels.bandwidth import _gamma_centers_from_distance_cache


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


def search_block(cache, index, params, score, bounds, center, options, *, prefix, fit, build, adaptive=False):
    """Compare all families to the same incumbent, sharing distances by metric."""
    initial = cache.kernel_types[index]
    gammas = params[prefix + "gammas"]
    best = cache, params, score
    stages = []
    other_cache = other_center = None

    def evaluate(family, factors):
        nonlocal other_cache, other_center, best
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
        for factor in factors:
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
        return stage.best_score_

    alternatives = [family for family in options if family != initial]
    if adaptive:
        scores = {family: evaluate(family, (1.,)) for family in alternatives}
        for family in sorted(alternatives, key=scores.get, reverse=True)[:2]:
            evaluate(family, (0.5, 2.))
    else:
        for family in alternatives:
            evaluate(family, (0.5, 1., 2.))
    return *best, stages


def diverse_starts(stage, prefix):
    """Greedy maximin distance in log(alpha, gammas) within the best decile."""
    scores = stage.cv_results_["mean_test_score"]
    ranked = [i for i in np.argsort(-scores, kind="stable") if np.isfinite(scores[i])]
    if len(ranked) < 3:
        raise ValueError("Multistart requires three valid broad-search points.")
    pool = ranked[:max(3, int(np.ceil(len(ranked) / 10)))]
    params = [stage.cv_results_["params"][i] for i in pool]
    x = np.log([[p[prefix + "alpha"], *p[prefix + "gammas"]] for p in params])
    chosen = [0]
    for _ in range(2):
        distances = np.linalg.norm(x[:, None] - x[chosen], axis=2).min(axis=1)
        distances[chosen] = -1
        chosen.append(int(distances.argmax()))
    return [int(pool[i]) for i in chosen]


def changed_blocks(before, after, prefix, count):
    """Order by largest multiplicative movement in gamma or simplex weight."""
    def log_values(params):
        return np.log(np.maximum([params[prefix + key] for key in ("gammas", "kernel_weights")],
                                 np.finfo(float).tiny))
    changes = np.max(np.abs(log_values(after) - log_values(before)), axis=0)
    return np.argsort(-changes, kind="stable")[:count].tolist()


def restore_block(cache, index, family, build):
    current = cache.kernel_types[index]
    if (current == "laplacian") != (family == "laplacian"):
        cache = replace_component(cache, build(index, family), index)
    types = list(cache.kernel_types)
    types[index] = family
    return replace(cache, kernel_types=types)


def run_schedule(schedule, broad, locals_, starts, initial_types, dense_trials, prefix,
                 sweep, restore, tune, journal, random_observations):
    """Retain scores and parameters for each branch, never its distance cache."""
    count = len(initial_types)
    multi = schedule.mode == "multistart"
    finalists = []
    for branch, (index, local) in enumerate(zip(starts, locals_, strict=True)):
        score = float(broad.cv_results_["mean_test_score"][index])
        params = broad.cv_results_["params"][index] | {prefix + "kernel_weights": [1 / count] * count}
        if local.best_score_ > score:
            score, params = local.best_score_, local.best_params_
        finalists.append((score, branch, params))
    finalists.sort(key=lambda x: -x[0])
    if journal and multi:
        journal.append(dict(event="local_ranking", branches=[b + 1 for _, b, _ in finalists],
                            scores=[s for s, _, _ in finalists]))

    def compatible(types):
        if random_observations is None:
            return None
        return list(random_observations) if types == list(initial_types) else []

    screened = []
    for i, (score, branch, params) in enumerate(finalists[:2]):
        if i:
            restore(initial_types)
        params, score, types = sweep(params, score, range(count), i + 1)
        screened.append((params, score, types, branch))

    results = []
    refined = []
    for i, (params, score, types, branch) in enumerate(screened):
        restore(types)
        observations = compatible(types)
        result = tune(params, score, types, schedule.first_trials, 1 if multi else 2, i, observations)
        results.append(result)
        before = params
        if result.best_score_ > score:
            score, params = result.best_score_, result.best_params_
        if not multi:
            indices = (changed_blocks(before, params, prefix, schedule.revisit_blocks)
                       if schedule.revisit_blocks else list(range(count)))
            params, score, updated = sweep(params, score, indices, 2)
            if types != updated:
                observations = compatible(updated)
            types = updated
        refined.append((score, params, types, branch, observations))

    score, params, types, branch, observations = max(refined, key=lambda item: item[0])
    if journal and multi:
        journal.append(dict(event="branch_selected", branch=branch + 1, score=score, kernel_types=types))
    restore(types)
    remaining = dense_trials - len(screened) * schedule.first_trials
    results.append(tune(params, score, types, remaining, 2, len(screened), observations))
    history = [row for result in results for row in result.search_history_]
    return replace(max(results, key=lambda r: r.best_score_),
                   search_history_=[dict(row, iteration=i) for i, row in enumerate(history, 1)],
                   round_results_=tuple(r for result in results for r in (result.round_results_ or (result,))))
