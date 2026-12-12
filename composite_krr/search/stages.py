"""Build the broad and local random stages and recentered Bayesian rounds."""
import logging
from dataclasses import replace
from time import perf_counter

import numpy as np

from composite_krr.kernels.bandwidth import (
    _narrow_log_bounds_around,
)
from composite_krr.reporting.logging_utils import time_dif
from composite_krr.search.bayesian import fit_bayesian_search
from composite_krr.search.parameters import (
    _branch_seed,
    _clone_with_params,
    _complete_unprefixed_params_from_estimator,
    _complete_unprefixed_params_from_search,
)
from composite_krr.search.random import _fit_search
from composite_krr.search.sampling import (
    SimplexWeightDistribution,
    _average_kernel_weights,
    _top_candidate_params,
    _top_k_log_bounds,
    _uniform_weights,
    make_param_distributions,
)

time_log = logging.getLogger("timing")
logger = logging.getLogger("search")


def _fit_random_stages(
    estimator, X, y, *, n_components, n_terms, prefix, alpha_bounds, gamma_prior_bounds,
    component_gamma_bounds, kernel_weight_bounds, n_iter_stage1, n_iter_stage2, n_iter_stage3,
    refine_decades, top_k_fraction, top_k_min_candidates, top_k_padding_decades,
    stage3_weight_concentration, multistart, random_state, journal, stage_clock, fit_options,
):
    """Run the broad search, local branches and optional top-k refinement in order."""
    stage1_estimator = _clone_with_params(
        estimator,
        prefix=prefix,
        kernel_weights=_uniform_weights(n_terms).tolist(),
    )
    logger.warning(
        "Beginning Stage 1 broad alpha/gamma scale search with equal "
        f"weights. [{n_iter_stage1} iterations]"
    )
    time_stage1_start = stage_clock()
    stage1 = _fit_search(
        stage1_estimator,
        X,
        y,
        journal=journal,
        param_distributions=make_param_distributions(
            n_components,
            n_terms=n_terms,
            alpha_bounds=alpha_bounds,
            gamma_bounds=gamma_prior_bounds,
            prefix=prefix,
            include_kernel_weights=False,
        ),
        n_iter=n_iter_stage1,
        random_state=random_state,
        stage_name="Stage 1",
        **fit_options,
    )
    time_stage1_end = stage_clock()
    time_log.info(f"Stage 1 completed in {time_dif(time_stage1_start, time_stage1_end)}.")

    stage1_best_params = _complete_unprefixed_params_from_search(
        stage1,
        n_components=n_components,
    )
    time_stage2_start = stage_clock()
    local_trials = n_iter_stage2 // 3 if multistart else n_iter_stage2

    def fit_local(center, seed, name):
        stage2_alpha_bounds = _narrow_log_bounds_around(
            center["alpha"],
            alpha_bounds,
            refine_decades,
        )
        stage2_gamma_bounds = [
            _narrow_log_bounds_around(gamma, legal_bounds, refine_decades)
            for gamma, legal_bounds in zip(
                center["gammas"],
                component_gamma_bounds,
            )
        ]

        logger.warning(
            "Beginning Stage 2 local alpha/gamma search with simplex weights. "
            f"[{local_trials} iterations]"
        )
        return _fit_search(
            estimator,
            X,
            y,
            journal=journal,
            param_distributions=make_param_distributions(
                n_components,
                n_terms=n_terms,
                alpha_bounds=stage2_alpha_bounds,
                gamma_bounds=stage2_gamma_bounds,
                kernel_weight_bounds=kernel_weight_bounds,
                prefix=prefix,
            ),
            n_iter=local_trials,
            random_state=seed,
            stage_name=name,
            **fit_options,
        )

    starts = []
    local_stages = []
    if multistart:
        from composite_krr.kernels.families import diverse_starts
        starts = diverse_starts(stage1, prefix)
        if journal:
            journal.append(dict(event="diverse_starts", stage1_trials=[i + 1 for i in starts]))
        for branch, index in enumerate(starts):
            center = {k.removeprefix(prefix): v for k, v in stage1.cv_results_["params"][index].items()}
            local_stages.append(fit_local(center, _branch_seed(random_state, branch), f"Local {branch+1}"))
    else:
        local_stages.append(fit_local(stage1_best_params, random_state, "Stage 2"))
    stage2 = local_stages[0]
    time_stage2_end = stage_clock()
    time_log.info(f"Stage 2 completed in {time_dif(time_stage2_start, time_stage2_end)}.")

    if n_iter_stage3 > 0:
        stage2_top_params = _top_candidate_params(
            stage2,
            fraction=top_k_fraction,
            min_candidates=top_k_min_candidates,
        )
        stage3_alpha_bounds = _top_k_log_bounds(
            stage2_top_params,
            lambda params: params[f"{prefix}alpha"],
            legal_bounds=alpha_bounds,
            padding_decades=top_k_padding_decades,
        )
        stage3_gamma_bounds = [
            _top_k_log_bounds(
                stage2_top_params,
                lambda params, component_index=component_index: (
                    params[f"{prefix}gammas"][component_index]
                ),
                legal_bounds=component_gamma_bounds[component_index],
                padding_decades=top_k_padding_decades,
            )
            for component_index in range(n_components)
        ]
        stage3_weight_distribution = None
        if n_terms > 1:
            stage3_weight_distribution = SimplexWeightDistribution(
                n_terms,
                center=_average_kernel_weights(
                    stage2_top_params,
                    key=f"{prefix}kernel_weights",
                    n_components=n_terms,
                ),
                concentration=stage3_weight_concentration,
            )

        logger.warning(
            "Beginning Stage 3 top-k alpha/gamma refinement with centered "
            f"simplex weights. [{n_iter_stage3} iterations]"
        )
        time_stage3_start = stage_clock()
        stage3 = _fit_search(
            estimator,
            X,
            y,
            journal=journal,
            param_distributions=make_param_distributions(
                n_components,
                n_terms=n_terms,
                alpha_bounds=stage3_alpha_bounds,
                gamma_bounds=stage3_gamma_bounds,
                kernel_weight_bounds=kernel_weight_bounds,
                prefix=prefix,
                kernel_weight_distribution=stage3_weight_distribution,
            ),
            n_iter=n_iter_stage3,
            random_state=random_state,
            stage_name="Stage 3",
            **fit_options,
        )
        time_stage3_end = stage_clock()
        time_log.info(f"Stage 3 completed in {time_dif(time_stage3_start, time_stage3_end)}.")
        stage3_timing_label = "Training: Stage III"
    else:
        logger.warning("Skipping Stage 3 because n_iter_stage3 is 0.")
        time_stage3_start = 0.0
        time_stage3_end = 0.0
        stage3 = None
        stage3_timing_label = "Training: Stage III (Skipped)"

    timings = [
        (time_stage1_start, time_stage1_end, "Training: Stage I"),
        (time_stage2_start, time_stage2_end, "Training: Stage II"),
        (time_stage3_start, time_stage3_end, stage3_timing_label),
    ]
    return stage1, local_stages, stage3, starts, timings


def _fit_bayesian_rounds(
    estimator, X, y, *, initial_params, initial_score, n_components,
    alpha_bounds, gamma_bounds, rounds, refine_decades, n_trials,
    prefix, random_state, timeout, stage_name,
    recenter=True, reuse_observations=False, initial_observations=None, observation_output=None, **kwargs,
):
    """Recenter only within this independent run, under one total trial/time cap."""
    incumbent = dict(initial_params)
    incumbent_score = initial_score
    results = []
    observations = list(initial_observations or []) if reuse_observations else None
    started = perf_counter()
    for index in range(rounds):
        remaining = None if timeout is None else max(0., timeout - (perf_counter() - started))
        # Always permit the first call to preserve the legacy timeout path.
        if index and remaining is not None and remaining <= 0:
            break
        center = {k.removeprefix(prefix): v for k, v in (incumbent if recenter else initial_params).items()}
        seed = random_state
        if index and isinstance(random_state, int):
            seed = int(np.random.SeedSequence([random_state, index]).generate_state(1)[0])
        round_name=stage_name if rounds == 1 else f'{stage_name} round {index + 1}/{rounds}'
        result = fit_bayesian_search(
            estimator, X, y, initial_params=incumbent, n_components=n_components,
            alpha_bounds=_narrow_log_bounds_around(center['alpha'], alpha_bounds, refine_decades),
            gamma_bounds=[_narrow_log_bounds_around(g, legal, refine_decades)
                          for g, legal in zip(center['gammas'], gamma_bounds)],
            kernel_weight_center=center['kernel_weights'],
            observations=observations,
            n_trials=n_trials // rounds + int(index < n_trials % rounds),
            prefix=prefix, random_state=seed, timeout=timeout if rounds == 1 else remaining,
            stage_name=round_name,
            **kwargs,
        )
        results.append(result)
        if observations is not None:
            trials = result.study.get_trials(deepcopy=False)
            imported = sum(bool(trial.user_attrs.get("reused_observation")) for trial in trials)
            for trial in trials:
                if trial.user_attrs.get('reused_observation') or trial.value is None:
                    continue
                from composite_krr.search.bayesian_trials import (
                    _params_from_bayesian_trial,
                )
                observations.append(dict(
                    params=_params_from_bayesian_trial(trial.params,n_components=n_components,
                                                       n_terms=len(center['kernel_weights'])),
                    split_scores=trial.user_attrs.get('split_scores',[]),
                    source_stage=round_name,source_trial=trial.number+1-imported))
        if result.best_score_ > incumbent_score:
            incumbent, incumbent_score = dict(result.best_params_), result.best_score_
    if observation_output is not None and observations is not None:
        observation_output[:] = observations
    if len(results) == 1:
        return results[0]
    history = []
    for index, result in enumerate(results, start=1):
        for record in result.search_history_:
            history.append(dict(record, round=index, round_iteration=record['iteration'],
                                iteration=len(history) + 1))
    best = max(results, key=lambda r: r.best_score_)
    return replace(best, search_history_=history, round_results_=tuple(results), stage_name=stage_name)


def _random_stage_observations(stages, *, n_components, prefix):
    """Retain actual raw candidates and scores; this function has no file input."""
    observations=[]
    for stage in stages:
        if stage is None:
            continue
        base=_complete_unprefixed_params_from_estimator(stage.estimator,n_components=n_components)
        for index,candidate in enumerate(stage.cv_results_['params']):
            params=base|{k.removeprefix(prefix):v for k,v in candidate.items()}
            scores=[stage.cv_results_[f'split{i}_test_score'][index] for i in range(stage.n_splits_)]
            observations.append(dict(params=params,split_scores=scores,
                source_stage=stage.stage_name,source_trial=index+1))
    return observations
