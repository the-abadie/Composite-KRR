"""Map the run schema to the shared search API."""

def search_options(spec, *, bayesian_trials):
    """Keep the main search and kernel contribution searches on the same settings."""
    return dict(
        task_couplings=spec.search.task_couplings if spec.model.mtl_mode == "coupled" else None,
        alpha_bounds=spec.search.alpha_bounds,
        gamma_bounds=spec.search.gamma_bounds,
        n_iter_stage1=spec.search.random.stage1,
        n_iter_stage2=spec.search.random.stage2,
        n_iter_stage3=spec.search.random.stage3,
        random_state=spec.search.seed if spec.search.seed is not None else spec.seed,
        n_jobs=spec.execution.n_jobs,
        random_search_blas_threads=spec.execution.blas_threads,
        prefix="regressor__",
        n_trials_bayesian=bayesian_trials,
        bayesian_timeout=spec.search.bayesian.timeout,
        bayesian_patience=spec.search.bayesian.patience,
        bayesian_batch_size=spec.search.bayesian.batch_size,
        use_distance_cache=spec.execution.distance_cache.enabled,
        distance_block_size=spec.execution.distance_cache.block_size,
        distance_dtype=(spec.execution.distance_cache.dtype or spec.execution.dtype),
        distance_cache_n_jobs=spec.execution.distance_cache.n_jobs,
        distance_cache_memory_fraction=spec.execution.distance_cache.memory_fraction,
        distance_cache_storage=spec.execution.distance_cache.storage,
        gamma_prior_max_samples=spec.search.gamma_prior_max_samples,
        cached_scoring_backend=spec.execution.backend,
        pytorch_device=spec.execution.torch.device,
        pytorch_devices=spec.execution.torch.devices,
        pytorch_candidate_batch_size=spec.execution.torch.candidate_batch_size,
        top_k_fraction=spec.search.top_k_fraction,
        top_k_min_candidates=spec.search.top_k_min_candidates,
        history_batch_size=spec.search.history_batch_size,
        gamma_prior_decades=spec.search.gamma_prior_decades,
        refine_decades=spec.search.refine_decades,
        top_k_padding_decades=spec.search.top_k_padding_decades,
        stage3_weight_concentration=spec.search.stage3_weight_concentration,
        bayesian_refine_decades=spec.search.bayesian.refine_decades,
        bayesian_rounds=spec.search.bayesian.rounds,
        bayesian_recenter=spec.search.bayesian.recenter,
        bayesian_reuse_observations=spec.search.bayesian.reuse_observations,
        bayesian_weight_logit_radius=spec.search.bayesian.weight_logit_radius,
        bayesian_min_delta_absolute=spec.search.bayesian.min_delta_absolute,
        bayesian_min_delta_relative=spec.search.bayesian.min_delta_relative,
        sampler_options=spec.search.bayesian.sampler.model_dump(),
    )


def fit_search(spec, estimator, X_train_val, y_train_val, cv, scoring, stage_clock):
    """Pass only training rows and the inner folds into model selection."""
    from composite_krr.search.orchestration import staged_random_search_cv

    names = [d.id for d in spec.descriptors]
    kernel_types = [d.kernel for d in spec.descriptors]
    search_clock = None
    if spec.search.paired_optimizer:
        from composite_krr.search.kite.budget import SearchClock
        search_clock = SearchClock(spec)
    return staged_random_search_cv(
        estimator,
        X_train_val,
        y_train_val,
        n_components=len(names),
        search_clock=search_clock,
        family_schedule=spec.search.family_schedule,
        kernel_family_cv=spec.search.kernel_family_cv,
        kernel_family_candidates=spec.search.kernel_family_candidates,
        scoring=scoring,
        cv=cv,
        search_output_dir=spec.output.directory,
        stage_clock=stage_clock,
        search_context={"descriptor_ids": names, "kernel_types": kernel_types,
                        "kernel_products": spec.kernel_products, "split_seed": spec.seed, "optimizer_seed": spec.search.seed if spec.search.seed is not None else spec.seed,
                        "target_space": spec.search.target_space,
                        "search_config": spec.search.model_dump(mode="json")},
        **search_options(spec, bayesian_trials=spec.search.bayesian.trials),
    )
