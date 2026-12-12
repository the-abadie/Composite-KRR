"""Coordinate random, Bayesian and KITE searches over the same CV folds."""
import logging
from contextlib import nullcontext
from time import perf_counter

import numpy as np
from sklearn.base import clone

from composite_krr.cv.nystrom_folds import is_nystrom_regressor
from composite_krr.cv.scoring import (
    cache_with_task_coupling,
)
from composite_krr.cv.targets import extract_regressor
from composite_krr.estimators.inputs import resolve_sequence
from composite_krr.kernels.bandwidth import (
    _as_component_bounds,
    _gamma_centers_from_distance_cache,
    estimate_gamma_bounds,
)
from composite_krr.kernels.mixing import kernel_term_count
from composite_krr.reporting.history import (
    log_random_search_improvements,
)
from composite_krr.reporting.logging_utils import time_dif
from composite_krr.search.cache import (
    _prepare_search_cache,
    alternate_builder,
)
from composite_krr.search.evidence import SearchJournal
from composite_krr.search.parameters import (
    _branch_seed,
    _clone_with_params,
    _complete_prefixed_params_from_search,
)
from composite_krr.search.random import _fit_search
from composite_krr.search.refit import (
    StagedRandomSearchResult,
    _best_search_stage,
    _finish_search,
)
from composite_krr.search.stages import (
    _fit_bayesian_rounds,
    _fit_random_stages,
    _random_stage_observations,
)

logger = logging.getLogger("search")

time_log = logging.getLogger("timing")


def _validate_search_budget(n_components, n_iter_stage1, n_iter_stage2, n_iter_stage3, *,
                            n_trials_bayesian, bayesian_patience, history_batch_size, bayesian_rounds):
    if n_components <= 0:
        raise ValueError(f"n_components must be positive, got {n_components}.")

    for stage, n_iter in {1: n_iter_stage1, 2: n_iter_stage2}.items():
        if n_iter <= 0:
            raise ValueError(f"n_iter_stage{stage} must be positive, got {n_iter}.")
    if n_iter_stage3 < 0:
        raise ValueError(f"n_iter_stage3 must be non-negative, got {n_iter_stage3}.")
    if n_trials_bayesian is not None and n_trials_bayesian < 0:
        raise ValueError(
            f"n_trials_bayesian must be non-negative, got {n_trials_bayesian}."
        )
    if bayesian_patience is not None and bayesian_patience <= 0:
        raise ValueError(
            "bayesian_patience must be positive when set, "
            f"got {bayesian_patience}."
        )

    if type(history_batch_size) is not int or history_batch_size <= 0:
        raise ValueError("history_batch_size must be a positive integer.")
    if type(bayesian_rounds) is not int or bayesian_rounds <= 0:
        raise ValueError("bayesian_rounds must be a positive integer.")
    if n_trials_bayesian and bayesian_rounds > n_trials_bayesian:
        raise ValueError("Bayesian rounds cannot exceed the positive total trial cap.")


def staged_random_search_cv(
    estimator,
    X,
    y,
    *,
    n_components: int,
    alpha_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float],
    kernel_weight_bounds: tuple[float, float] = (0.0, 1.0),
    n_iter_stage1: int,
    n_iter_stage2: int,
    n_iter_stage3: int,
    scoring: str,
    cv,
    random_state=None,
    n_jobs=None,
    random_search_blas_threads: int | None = 1,
    refit=True,
    prefix: str = "",
    n_trials_bayesian: int | None = None,
    bayesian_timeout: float | None = None,
    bayesian_patience: int | None = None,
    use_distance_cache: bool = True,
    distance_block_size: int = 1024,
    distance_dtype: np.dtype | type | str = np.float64,
    distance_cache_n_jobs: int | None = -1,
    distance_cache_memory_fraction: float = 0.80,
    distance_cache_storage: str = "device",
    gamma_prior_max_samples: int | None = None,
    gamma_prior_decades: float = 2.5,
    refine_decades: float = 1.0,
    top_k_fraction: float = 0.20,
    top_k_min_candidates: int = 3,
    top_k_padding_decades: float = 0.5,
    stage3_weight_concentration: float = 25.0,
    bayesian_refine_decades: float = 0.3,
    bayesian_rounds: int = 1,
    bayesian_recenter: bool = True,
    bayesian_reuse_observations: bool = False,
    bayesian_weight_logit_radius: float = 1.5,
    bayesian_min_delta_absolute: float = 0.0,
    bayesian_min_delta_relative: float = 0.0,
    sampler_options: dict | None = None,
    history_batch_size: int = 32,
    search_output_dir=None,
    search_context: dict | None = None,
    search_clock=None,
    kernel_family_cv: bool = False,
    kernel_family_candidates=None,
    family_schedule=None,
    task_couplings=None,
    cached_scoring_backend: str = "numpy",
    pytorch_device: str | None = "auto",
    pytorch_devices=None,
    pytorch_candidate_batch_size: int = 1,
    bayesian_batch_size: int = 1,
    stage_clock=perf_counter,
) -> StagedRandomSearchResult:
    _validate_search_budget(
        n_components, n_iter_stage1, n_iter_stage2, n_iter_stage3,
        n_trials_bayesian=n_trials_bayesian, bayesian_patience=bayesian_patience,
        history_batch_size=history_batch_size, bayesian_rounds=bayesian_rounds,
    )
    if kernel_family_candidates is not None and not kernel_family_cv:
        raise ValueError("kernel_family_candidates requires kernel_family_cv=True.")
    if family_schedule is not None:
        from composite_krr.config.schema import FamilySchedule
        family_schedule = FamilySchedule.model_validate(family_schedule)
        if not kernel_family_cv or kernel_term_count(extract_regressor(estimator), n_components) != n_components:
            raise ValueError("Family schedules require kernel_family_cv and additive blocks.")
    multistart = family_schedule is not None and family_schedule.mode == "multistart"
    dense_bayesian_trials = n_trials_bayesian
    if kernel_family_cv:
        if is_nystrom_regressor(extract_regressor(estimator)) or not use_distance_cache:
            raise ValueError("Kernel-family CV requires cached exact KRR.")
        from composite_krr.config.schema import family_search_options
        initial = resolve_sequence("kernel_types", extract_regressor(estimator).kernel_types, n_components, "rbf")
        options = family_search_options(initial, kernel_family_candidates)
        dense_bayesian_trials = (dense_bayesian_trials or 0) - 3 * n_components * (len(options) - 1)
        if family_schedule:
            dense_bayesian_trials = family_schedule.continuous_budget(
                n_components, len(options), (n_iter_stage1, n_iter_stage2, n_iter_stage3),
                n_trials_bayesian or 0, bayesian_rounds, bayesian_timeout, bayesian_patience)
        if dense_bayesian_trials < bayesian_rounds:
            raise ValueError("Kernel-family CV must leave one trial per Bayesian round.")
    from composite_krr.config.schema import TPESamplerConfig
    sampler_options = TPESamplerConfig.model_validate(sampler_options or {}).model_dump()
    settings = {
        "optimizer_seed": random_state, "n_components": n_components,
        "alpha_bounds": alpha_bounds, "gamma_bounds": gamma_bounds,
        "gamma_prior_max_samples": gamma_prior_max_samples,
        "gamma_prior_decades": gamma_prior_decades, "refine_decades": refine_decades,
        "top_k_fraction": top_k_fraction, "top_k_min_candidates": top_k_min_candidates,
        "top_k_padding_decades": top_k_padding_decades,
        "stage3_weight_concentration": stage3_weight_concentration,
        "history_batch_size": history_batch_size,
        "random_trials": [n_iter_stage1, n_iter_stage2, n_iter_stage3],
        "bayesian_trials": n_trials_bayesian, "bayesian_timeout": bayesian_timeout,
        "bayesian_patience": bayesian_patience,
        "bayesian_refine_decades": bayesian_refine_decades,
        "bayesian_rounds": bayesian_rounds,
        "bayesian_recenter": bayesian_recenter,
        "bayesian_reuse_observations": bayesian_reuse_observations,
        "bayesian_weight_logit_radius": bayesian_weight_logit_radius,
        "bayesian_min_delta_absolute": bayesian_min_delta_absolute,
        "bayesian_min_delta_relative": bayesian_min_delta_relative,
        "sampler": sampler_options, "scoring": str(scoring),
        "backend": cached_scoring_backend, "distance_dtype": str(distance_dtype),
        "random_candidate_batch_size": pytorch_candidate_batch_size,
        "bayesian_batch_size": bayesian_batch_size,
    }
    if task_couplings is not None:
        task_couplings = sorted(task_couplings)
        if (not task_couplings or task_couplings[0] != 0 or len(task_couplings) != len(set(task_couplings))
                or not all(np.isfinite(s) and 0 <= s <= 1 for s in task_couplings)):
            raise ValueError("task_couplings must be distinct strengths in [0, 1] including zero.")
        if getattr(extract_regressor(estimator), "task_coupling", 0.) != 0:
            raise ValueError("The coupling grid requires an uncoupled starting estimator.")
        settings["task_couplings"] = task_couplings
    if kernel_family_cv:
        if family_schedule:
            settings["family_schedule"] = family_schedule.model_dump()
        settings.update(kernel_family_cv=True, dense_bayesian_trials=dense_bayesian_trials)
        if kernel_family_candidates is not None:
            settings["kernel_family_candidates"] = list(options)
    manager = (SearchJournal(search_output_dir, settings=settings, context=search_context)
               if search_output_dir is not None else nullcontext(None))
    with manager as journal:
        regressor = extract_regressor(estimator)
        n_terms = kernel_term_count(regressor, n_components)
        using_nystrom = is_nystrom_regressor(regressor)
        from composite_krr.cv.memory import mark
        mixture = search_clock is not None and (
            search_clock.arm == "g3" or search_clock.arm.startswith("g4"))
        mark("cache")
        distance_cache, scoring_distance_cache, cache_timing = _prepare_search_cache(
            estimator, X, y, cv, enabled=use_distance_cache, using_nystrom=using_nystrom,
            mixture=mixture, search_output_dir=search_output_dir, n_components=n_components,
            block_size=distance_block_size, dtype=distance_dtype, n_jobs=distance_cache_n_jobs,
            memory_fraction=distance_cache_memory_fraction, storage=distance_cache_storage,
            cached_scoring_backend=cached_scoring_backend, pytorch_device=pytorch_device,
            pytorch_devices=pytorch_devices, stage_clock=stage_clock,
        )

        mark("bandwidth")
        time_gamma_start = stage_clock()
        component_gamma_bounds = _as_component_bounds(gamma_bounds, n_components)
        source_blocks = tuple(range(n_components))
        if mixture and distance_cache is not None:
            source_blocks = distance_cache.source_blocks
            component_gamma_bounds = [component_gamma_bounds[i] for i in source_blocks]
            excluded = [i for i in range(n_components) if i not in source_blocks]
            names = resolve_sequence("names", regressor.names, n_components, "desc")
            selection = dict(active_blocks=list(source_blocks), excluded_blocks=excluded,
                             excluded_ids=[names[i] for i in excluded])
            if excluded:
                logger.info("Excluded constant training blocks %s", selection["excluded_ids"])
            if journal is not None:
                journal.settings["kernel_block_selection"] = selection
                journal.append(dict(event="kernel_block_selection", **selection))
        gamma_centers = []
        gamma_prior_bounds = estimate_gamma_bounds(
            estimator,
            X,
            n_components=len(source_blocks),
            legal_gamma_bounds=component_gamma_bounds,
            decades=gamma_prior_decades,
            distance_cache=scoring_distance_cache if distance_cache_storage == "host" else distance_cache,
            dtype=distance_dtype,
            block_size=distance_block_size,
            max_samples=gamma_prior_max_samples,
            centers_out=gamma_centers,
            random_state=random_state,
            journal=journal,
        )
        time_gamma_end = stage_clock()
        time_log.debug("Bandwidth prior estimation completed in %s.", time_dif(time_gamma_start, time_gamma_end))

        scoring_distance_cache = cache_with_task_coupling(
            scoring_distance_cache, getattr(regressor, "task_coupling", 0.))
        if search_clock is not None:
            search_clock.start(scoring_distance_cache)
        build_alternate = None
        if kernel_family_cv or (search_clock is not None and search_clock.arm not in ("control", "g1", "g1_adaptive")):
            build_alternate, frozen_cv = alternate_builder(
                X, y, distance_cache, scoring_distance_cache, source_blocks,
                distance_block_size=distance_block_size, distance_dtype=distance_dtype,
                distance_cache_n_jobs=distance_cache_n_jobs,
                distance_cache_memory_fraction=distance_cache_memory_fraction,
                distance_cache_storage=distance_cache_storage,
                cached_scoring_backend=cached_scoring_backend,
                pytorch_device=pytorch_device, pytorch_devices=pytorch_devices,
            )

        if search_clock is not None:
            if search_clock.arm != "control":
                optimizer_options = {}
                if search_clock.arm.startswith("g4"):
                    from composite_krr.search.kite.optimization import optimize
                    optimizer_options["gamma_centers"] = gamma_centers
                else:
                    from composite_krr.search.kite.multistart import optimize
                start = stage_clock()
                # Transfer ownership so superseded GPU distances can be released during G2.
                pending_cache = [scoring_distance_cache]
                distance_cache = scoring_distance_cache = None
                stage = optimize(pending_cache.pop(), alpha_bounds, gamma_prior_bounds,
                                 component_gamma_bounds, random_state, prefix, journal, search_clock,
                                 build_alternate=build_alternate, source_blocks=source_blocks, **optimizer_options)
                search_clock.finish(journal)
                mark("refit")
                timings = [cache_timing,
                           (time_gamma_start, time_gamma_end, "Training: Bandwidth Prior Estimation"),
                           (start, stage_clock(), f"Training: {stage.stage_name} search")]
                final_params = stage.best_params_
                if search_clock.arm == "g3" or search_clock.arm.startswith("g4"):
                    from composite_krr.search.kite.screening import prune_mixture
                    final_params = prune_mixture(final_params, prefix)
                return _finish_search(stage, estimator, X, y, final_params, refit,
                                      cached_scoring_backend, stage_clock, timings, journal,
                                      stage1=stage, stage2=None, stage3=None)
        stage1, local_stages, stage3, starts, random_timings = _fit_random_stages(
            estimator, X, y, n_components=n_components, n_terms=n_terms, prefix=prefix,
            alpha_bounds=alpha_bounds, gamma_prior_bounds=gamma_prior_bounds,
            component_gamma_bounds=component_gamma_bounds, kernel_weight_bounds=kernel_weight_bounds,
            n_iter_stage1=n_iter_stage1, n_iter_stage2=n_iter_stage2, n_iter_stage3=n_iter_stage3,
            refine_decades=refine_decades, top_k_fraction=top_k_fraction,
            top_k_min_candidates=top_k_min_candidates, top_k_padding_decades=top_k_padding_decades,
            stage3_weight_concentration=stage3_weight_concentration, multistart=multistart,
            random_state=random_state, journal=journal, stage_clock=stage_clock,
            fit_options=dict(
                scoring=scoring,
                cv=cv,
                n_jobs=n_jobs,
                blas_threads=random_search_blas_threads,
                refit=False,
                distance_cache=scoring_distance_cache,
                cached_scoring_backend=cached_scoring_backend,
                pytorch_device=pytorch_device,
                pytorch_devices=pytorch_devices,
                pytorch_candidate_batch_size=pytorch_candidate_batch_size,
            ),
        )
        stage2 = local_stages[0]
        best_random_stage = _best_search_stage([stage1, *local_stages, stage3])
        final_params = _complete_prefixed_params_from_search(
            best_random_stage,
            prefix=prefix,
            n_components=n_components,
        )

        timings = [
            cache_timing,
            (time_gamma_start, time_gamma_end, "Training: Bandwidth Prior Estimation"),
            *random_timings,
        ]

        random_result = StagedRandomSearchResult(
            stage1=stage1,
            stage2=stage2,
            stage3=stage3,
            final_params=final_params,
            timings=timings
        )
        log_random_search_improvements(random_result, scoring=scoring, logger=logger)

        ordered = [stage1, *local_stages] if family_schedule else []
        family_stages = []
        original_estimator = estimator
        bayes_score = best_random_stage.best_score_
        reuse_random = bayesian_reuse_observations
        if kernel_family_cv:
            from composite_krr.kernels.families import search_block
            start = stage_clock()
            initial_types = scoring_distance_cache.kernel_types
            distance_cache = None

            def fit_flip(name, cache, candidates):
                trial_estimator = _clone_with_params(estimator, prefix=prefix, kernel_types=cache.kernel_types)
                return _fit_search(trial_estimator, X, y, journal=journal, n_components=n_components,
                    param_distributions=candidates, n_iter=len(candidates), scoring=scoring, cv=frozen_cv,
                    random_state=random_state, n_jobs=n_jobs, blas_threads=random_search_blas_threads,
                    refit=False, stage_name=f"Kernel family: {name}", distance_cache=cache,
                    cached_scoring_backend=cached_scoring_backend, pytorch_device=pytorch_device,
                    pytorch_devices=pytorch_devices, pytorch_candidate_batch_size=pytorch_candidate_batch_size,
                    allow_no_winner=True)

            def sweep(params, score, indices, label):
                nonlocal scoring_distance_cache
                centers = _gamma_centers_from_distance_cache(scoring_distance_cache, component_gamma_bounds)
                for index in indices:
                    scoring_distance_cache, params, score, stages = search_block(
                        scoring_distance_cache, index, params, score, component_gamma_bounds[index],
                        centers[index], options, prefix=prefix, fit=fit_flip, build=build_alternate,
                        adaptive=family_schedule is not None)
                    family_stages.extend(stages)
                    if family_schedule:
                        ordered.extend(stages)
                types = list(scoring_distance_cache.kernel_types)
                reuse = bayesian_reuse_observations and types == list(initial_types)
                if journal:
                    journal.append(dict(event="kernel_family_selected", kernel_types=types,
                                        score=score, reuse_fixed_family_observations=reuse,
                                        sweep=label, blocks=list(indices)))
                return params, score, types

            def restore(types):
                nonlocal scoring_distance_cache
                from composite_krr.kernels.families import restore_block
                for i, family in enumerate(types):
                    if family != scoring_distance_cache.kernel_types[i]:
                        scoring_distance_cache = restore_block(scoring_distance_cache, i, family, build_alternate)

            if not family_schedule:
                final_params, bayes_score, types = sweep(final_params, bayes_score, range(n_components), 1)
                estimator = _clone_with_params(estimator, prefix=prefix, kernel_types=types)
                reuse_random = reuse_random and types == list(initial_types)
                timings.append((start, stage_clock(), "Training: Kernel family CV and alternate distances"))

        def refine(model, params, score, trials, rounds, seed, name, observations):
            return _fit_bayesian_rounds(
                model,
                X,
                y,
                n_components=n_components,
                alpha_bounds=alpha_bounds,
                gamma_bounds=component_gamma_bounds,
                rounds=rounds,
                recenter=bayesian_recenter,
                reuse_observations=bayesian_reuse_observations,
                initial_observations=observations, observation_output=observations,
                refine_decades=bayesian_refine_decades,
                initial_score=score,
                kernel_weight_bounds=kernel_weight_bounds,
                initial_params=params,
                journal=journal,
                sampler_options=sampler_options,
                min_delta_absolute=bayesian_min_delta_absolute,
                min_delta_relative=bayesian_min_delta_relative,
                scoring=scoring,
                cv=cv,
                random_state=seed,
                n_jobs=n_jobs,
                blas_threads=random_search_blas_threads,
                timeout=bayesian_timeout,
                patience=bayesian_patience,
                n_trials=trials,
                prefix=prefix,
                stage_name=name,
                refit=False,
                distance_cache=scoring_distance_cache,
                kernel_weight_logit_radius=bayesian_weight_logit_radius,
                cached_scoring_backend=cached_scoring_backend,
                pytorch_device=pytorch_device,
                pytorch_devices=pytorch_devices,
                pytorch_candidate_batch_size=pytorch_candidate_batch_size,
                bayesian_batch_size=bayesian_batch_size,
            )

        bayesian_stage = None
        if family_schedule:
            from composite_krr.kernels.families import run_schedule
            def tune(params, score, types, trials, rounds, index, observations):
                model = _clone_with_params(estimator, prefix=prefix, kernel_types=types)
                result = refine(model, params, score, trials, rounds, _branch_seed(random_state, index),
                                f"Bayes {index+1}", observations)
                ordered.append(result)
                return result

            bayesian_stage = run_schedule(
                family_schedule, stage1, local_stages, starts if multistart else [stage1.best_index_],
                initial_types, dense_bayesian_trials, prefix, sweep, restore, tune, journal,
                _random_stage_observations([stage1, *local_stages], n_components=n_components, prefix=prefix)
                if reuse_random else None)
            timings.append((start, stage_clock(), "Training: Adaptive family CV and Bayesian refinement"))
        elif dense_bayesian_trials:
            time_bayes_start = stage_clock()
            bayesian_stage = refine(estimator, final_params, bayes_score, dense_bayesian_trials,
                                    bayesian_rounds, random_state, "Bayesian search",
                                    _random_stage_observations([stage1, stage2, stage3],
                                        n_components=n_components, prefix=prefix) if reuse_random else None)
            time_bayes_end:float = stage_clock()
            time_log.info(f"Final stage completed in {time_dif(time_bayes_start, time_bayes_end)}.")

            timings.append((time_bayes_start, time_bayes_end, "Training: Stage IV"))
        else:
            timings.append((0., 0., "Training: Stage IV (Skipped)"))

        selected_stage = _best_search_stage(
            ordered or [
                stage
                for stage in (stage1, stage2, stage3, *family_stages, bayesian_stage)
                if stage is not None
            ]
        )
        final_params = _complete_prefixed_params_from_search(
            selected_stage,
            prefix=prefix,
            n_components=n_components,
        )
        if kernel_family_cv:
            final_params[prefix + "kernel_types"] = resolve_sequence(
                "kernel_types", extract_regressor(selected_stage.estimator).kernel_types, n_components, "rbf")
        coupling_stage = None
        if task_couplings is not None:
            # Scalar targets have no cross-task covariance.
            strengths = task_couplings if np.asarray(y).reshape(len(y), -1).shape[1] > 1 else [0.]
            start = stage_clock()
            coupling_stage = _fit_search(
                clone(estimator).set_params(**final_params), X, y,
                param_distributions={f"{prefix}task_coupling": strengths},
                n_iter=len(strengths), scoring=scoring, cv=cv, random_state=random_state,
                n_jobs=n_jobs, blas_threads=random_search_blas_threads, refit=False,
                stage_name="Task coupling", journal=journal, n_components=n_components,
                distance_cache=scoring_distance_cache, cached_scoring_backend=cached_scoring_backend,
                pytorch_device=pytorch_device, pytorch_devices=pytorch_devices,
                pytorch_candidate_batch_size=pytorch_candidate_batch_size,
            )
            timings.append((start, stage_clock(), "Training: Task Coupling"))
            selected_stage = _best_search_stage([selected_stage, coupling_stage])
            final_params[f"{prefix}task_coupling"] = (
                coupling_stage.best_params_[f"{prefix}task_coupling"] if selected_stage is coupling_stage else 0.)
        elif getattr(regressor, "task_coupling", 0.):
            final_params[f"{prefix}task_coupling"] = regressor.task_coupling
        if search_clock is not None:
            search_clock.finish(journal)
        if refit and (distance_cache is not None or scoring_distance_cache is not None):
            start = stage_clock()
            distance_cache = scoring_distance_cache = None
            timings.append((start, stage_clock(), "Training: Distance Cache Reference Release"))
        return _finish_search(
            selected_stage, original_estimator, X, y, final_params, refit,
            cached_scoring_backend, stage_clock, timings, journal,
            stage1=stage1, stage2=stage2, stage3=stage3, bayesian_stage=bayesian_stage,
            coupling_stage=coupling_stage, family_stages=tuple(family_stages),
            extra_local_stages=tuple(local_stages[1:]), ordered_stages=tuple(ordered),
        )
