"""Scientific workflow driven by a validated RunConfig object."""
import logging
import random

import numpy as np
from numpy.typing import NDArray

import preparation
import preprocess
import postprocess
from class_CompositeDescriptor import CompositeDescriptor
from class_Target import Target
from kernel_contributions import evaluate_kernel_contributions
from estimator_factory import make_composite_krr_regressor
from search_random import staged_random_search_cv
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, PredefinedSplit
from utilities import configure_logging, time_dif
from time import perf_counter, process_time, time
from pathlib import Path
from streaming_evaluation import predict_held_out, diagnostic_plot_sample
from target_scoring import make_target_scorer

def warm_up_execution(execution):
    """Initialize CUDA distance/solve operations without consuming random state."""
    if execution.backend != "pytorch" or not execution.torch.warmup_size:
        return {"seconds": 0.0, "devices": [], "matrix_size": 0}
    from composite_krr.torch_runtime import require_torch
    torch = require_torch()
    requested = execution.torch.devices or [execution.torch.device or "auto"]
    if requested == "auto":
        requested = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    elif isinstance(requested, str):
        requested = [requested]
    devices = []
    for name in requested:
        if name == "auto":
            name = "cuda:0" if torch.cuda.is_available() else "cpu"
        device = torch.device(name)
        if device.type == "cuda" and str(device) not in devices:
            devices.append(str(device))
    for device in devices:
        torch.cuda.synchronize(device)
    started = perf_counter()
    size = execution.torch.warmup_size
    dtype = getattr(torch, execution.dtype)
    with torch.no_grad():
        for device in devices:
            x = (torch.arange(size * 32, dtype=dtype, device=device).reshape(size, 32) % 17) / 17
            distances = torch.cdist(x, x).square()
            kernel = torch.exp(-distances) + torch.eye(size, dtype=dtype, device=device)
            factor = torch.linalg.cholesky(kernel)
            solution = torch.cholesky_solve(torch.ones((size, 1), dtype=dtype, device=device), factor)
            _ = kernel @ solution
            torch.cuda.synchronize(device)
    return {"seconds": perf_counter() - started, "devices": devices, "matrix_size": size,
            "dtype": execution.dtype, "random_state_consumed": False}

def _execute(spec):
    cpu_ticks = {}

    def stage_clock():
        wall = perf_counter()
        cpu_ticks[wall] = process_time()
        return wall

    started_unix = time()
    time_0 = stage_clock()
    logger = logging.getLogger("CKRR")
    time_log = logging.getLogger("timing")
    names = [d.id for d in spec.descriptors]
    paths = [d.path for d in spec.descriptors]
    normalizations = [preprocess.descriptor_preprocessing(d) for d in spec.descriptors]
    products = [[names.index(name) for name in factors] for factors in spec.kernel_products]
    predefined = spec.split.mode == "predefined"
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    time_end_initialization = stage_clock()

    target_label = spec.target.name
    if not target_label or target_label == "target":
        target_label = Path(spec.target.path).stem
    logger.info("%s | seed %s | %d blocks | %s %s | %s",
                target_label, spec.seed, len(names), spec.execution.backend,
                spec.execution.dtype, spec.target.normalization)
    # 1) Load Descriptor
    time_start_prepare_descriptor:float = stage_clock()
    descriptors = CompositeDescriptor(
        names=names, paths=paths, normalizations=normalizations,
        archive_keys=[d.archive_key for d in spec.descriptors],
    )
    descriptors.load_descriptor_blocks()
    DESCRIPTOR_ORDER: int = len(descriptors.blocks)
    time_end_prepare_descriptor:float = perf_counter()
    time_log.debug(f"Descriptor prepared in "
                  f"{time_dif(time_start_prepare_descriptor, time_end_prepare_descriptor)}.")

    # 2) Load Target
    time_start_prepare_target:float = perf_counter()
    target = Target(name=spec.target.name, path=Path(spec.target.path), normalization=spec.target.normalization)
    target_data = (target.load_target_from_npz() if Path(spec.target.path).suffix.lower() == ".npz"
                   else target.load_target_from_npy())
    TARGET_LENGTH: int = target.n_samples

    preparation.validate_descriptor_target_lengths(descriptors.blocks, target_data)
    time_end_prepare_target:float = stage_clock()

    time_log.debug(f"Target prepared in {time_dif(time_start_prepare_target, time_end_prepare_target)}.")

    # 3) Split/Validate
    time_start_prepare_splits:float = stage_clock()
    if not predefined:
        pool_size = spec.split.n_samples or TARGET_LENGTH
        if pool_size > TARGET_LENGTH:
            raise ValueError(f"split.n_samples={pool_size} exceeds the target length {TARGET_LENGTH}.")
        valid_idx = (np.arange(TARGET_LENGTH, dtype=int) if pool_size == TARGET_LENGTH
                     else rng.choice(TARGET_LENGTH, size=pool_size, replace=False))
        N_SAMPLES_REMAIN = len(valid_idx)
        N_TRAIN_VAL = spec.split.training_count(N_SAMPLES_REMAIN)
        if not spec.split.n_folds <= N_TRAIN_VAL < N_SAMPLES_REMAIN:
            raise ValueError("Training count must be at least n_folds and leave held-out test samples.")
        if spec.split.stratify and spec.split.n_strata > N_TRAIN_VAL:
            raise ValueError("split.n_strata cannot exceed the training count.")
        N_TEST: int = N_SAMPLES_REMAIN - N_TRAIN_VAL

        logger.debug(f"{N_TRAIN_VAL} samples to be used for training/validation.")
        logger.debug(f"{N_TEST} samples to be held-out for testing.")

        if spec.split.stratify:
            idx_train_local, idx_test_local = preparation.stratified_selection_with_remainder(
                target=target_data[valid_idx],
                n_strata=spec.split.n_strata,
                n_total=N_TRAIN_VAL,
                rng=rng,
            )
            idx_train_val = valid_idx[idx_train_local]
            idx_test = valid_idx[idx_test_local]

        else:
            idx_train_val, idx_test = preparation.randomized_selection_with_remainder(
                arr=valid_idx, N=N_TRAIN_VAL, rng=rng)

        cv = KFold(n_splits=spec.split.n_folds, shuffle=True, random_state=spec.seed)

    else: # Using pre-defined splits. Separate config validation.
        predef_idx_train: NDArray = np.asarray(np.load(spec.split.train_indices))
        predef_idx_val: list[NDArray] = preparation.load_predefined_validation_folds(
            spec.split.validation_folds
        )
        predef_idx_test: NDArray = np.asarray(np.load(spec.split.test_indices))

        preparation.validate_predefined_splits(
            predef_idx_train,
            predef_idx_val,
            predef_idx_test,
            TARGET_LENGTH,
        )

        idx_train_val = np.concatenate([predef_idx_train, *predef_idx_val])
        idx_test = predef_idx_test

        test_fold = np.full(len(idx_train_val), -1, dtype=int)
        offset = len(predef_idx_train)

        for fold_id, fold_val_idx in enumerate(predef_idx_val):
            n_val = len(fold_val_idx)
            test_fold[offset : offset + n_val] = fold_id
            offset += n_val

        cv = PredefinedSplit(test_fold=test_fold)

    time_end_prepare_splits:float = stage_clock()

    time_log.debug(f"Splits prepared in {time_dif(time_start_prepare_splits, time_end_prepare_splits)}.")

    logger.info("%d training/CV rows | %d folds | %d held out",
                len(idx_train_val), cv.get_n_splits(), len(idx_test))
    # 4) Begin Training
    warmup = warm_up_execution(spec.execution)
    time_log.debug("Execution warm-up: %s", warmup)
    if warmup["devices"]:
        time_log.info("Warm-up on %s in %.2f s", ", ".join(warmup["devices"]), warmup["seconds"])
    time_start_training:float = stage_clock()

    X_train_val = preprocess.descriptor_blocks_to_sample_matrix(descriptors, idx_train_val)
    y_train_val = target_data[idx_train_val]
    kernel_types = [d.kernel for d in spec.descriptors]
    pca_components = [d.pca_components for d in spec.descriptors]
    pca_whiten = [d.pca_whiten for d in spec.descriptors]
    krr_backend = spec.model.backend

    base_estimator = make_composite_krr_regressor(
        krr_backend=krr_backend,
        names=names,
        kernel_types=kernel_types,
        kernel_products=products,
        normalizations=normalizations,
        pca_components=pca_components,
        pca_whiten=pca_whiten,
        normalize_kernel_weights=True,
        compute_dtype=spec.execution.dtype,
        nystrom_n_landmarks=spec.model.nystrom.n_landmarks,
        nystrom_landmark_selection=spec.model.nystrom.landmark_selection,
        random_state=spec.seed,
        nystrom_backend=spec.execution.backend,
        pytorch_device=spec.execution.torch.device,
        pytorch_predict_batch_size=spec.execution.torch.predict_batch_size,
        nystrom_batch_size=spec.model.nystrom.batch_size,
        nystrom_eigenvalue_floor=spec.model.nystrom.eigenvalue_floor,
        linear_baseline=spec.model.linear_baseline,
    )
    estimator_type = TransformedTargetRegressor
    readout_settings = {}
    if spec.target.readout is not None:
        from target_readout import ExtensiveTargetRegressor
        estimator_type = ExtensiveTargetRegressor
        readout_settings["readout"] = spec.target.readout.model_dump(mode="json")
    estimator = estimator_type(
        regressor=base_estimator,
        transformer=preprocess.make_target_preprocessor(spec.target.normalization, smooth_inverse=spec.target.smooth_inverse),
        **readout_settings,
    )

    scoring = make_target_scorer(spec.search.scoring, spec.search.target_space)
    use_distance_cache = spec.execution.distance_cache.enabled
    if not spec.execution.distance_cache.enabled and krr_backend == "nystrom":
        logger.warning(
            "Nyström backend is running without landmark distance caching; "
            "hyperparameter search will refit every candidate/fold through sklearn."
        )

    task_couplings = spec.search.task_couplings if spec.model.mtl_mode == "coupled" else None
    time_end_training_preparation = stage_clock()
    search_clock = None
    if spec.search.paired_optimizer:
        from g1 import SearchClock
        search_clock = SearchClock(spec)
    search_result = staged_random_search_cv(
        estimator,
        X_train_val,
        y_train_val,
        n_components=DESCRIPTOR_ORDER,
        search_clock=search_clock,
        family_schedule=spec.search.family_schedule,
        kernel_family_cv=spec.search.kernel_family_cv,
        kernel_family_candidates=spec.search.kernel_family_candidates,
        task_couplings=task_couplings,
        alpha_bounds=spec.search.alpha_bounds,
        gamma_bounds=spec.search.gamma_bounds,
        n_iter_stage1=spec.search.random.stage1,
        n_iter_stage2=spec.search.random.stage2,
        n_iter_stage3=spec.search.random.stage3,
        scoring=scoring,
        cv=cv,
        random_state=spec.search.seed if spec.search.seed is not None else spec.seed,
        n_jobs=spec.execution.n_jobs,
        random_search_blas_threads=spec.execution.blas_threads,
        prefix="regressor__",
        n_trials_bayesian=spec.search.bayesian.trials,
        bayesian_timeout=spec.search.bayesian.timeout,
        bayesian_patience=spec.search.bayesian.patience,
        bayesian_batch_size=spec.search.bayesian.batch_size,
        use_distance_cache=use_distance_cache,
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
        search_output_dir=spec.output.directory,
        stage_clock=stage_clock,
        search_context={"descriptor_ids": names, "kernel_types": kernel_types,
                        "kernel_products": spec.kernel_products, "split_seed": spec.seed, "optimizer_seed": spec.search.seed if spec.search.seed is not None else spec.seed,
                        "target_space": spec.search.target_space,
                        "search_config": spec.search.model_dump(mode="json")},
    )
    from composite_krr.cv_memory import mark
    mark("evaluation")
    time_end_training:float = stage_clock()

    time_log.info(f"Training completed in {time_dif(time_start_training, time_end_training)}.")

    # 5) Postprocessing
    time_start_postprocessing:float = stage_clock()
    best_cv_score = search_result.best_score_
    if postprocess._is_negative_error_scorer(scoring):
        best_cv_score = -best_cv_score

    metric = {"neg_mean_absolute_error": "MAE", "neg_root_mean_squared_error": "RMSE"}.get(
        spec.search.scoring, spec.search.scoring.removeprefix("neg_"))
    logger.warning("Best CV %s (%s) %.7g", metric, spec.search.target_space, best_cv_score)
    logger.debug(f"Best hyperparameters: {search_result.best_params_}")

    kernel_alignment_summary = None
    kernel_alignment_timings = []
    if spec.reporting.kernel_alignment.enabled:
        from kernel_alignment import analyze_kernel_alignment
        alignment_start = stage_clock()
        alignment = analyze_kernel_alignment(
            search_result.best_estimator_, X_train_val,
            sample_indices=idx_train_val,
            max_samples=spec.reporting.kernel_alignment.max_samples,
            include_products=spec.reporting.kernel_alignment.include_products,
            include_target=spec.reporting.kernel_alignment.include_target,
            y=y_train_val if spec.reporting.kernel_alignment.include_target else None,
            target_space=spec.reporting.kernel_alignment.target_space,
            target_names=target.column_names,
            random_state=spec.seed, output_dir=spec.output.directory,
        )
        alignment_end = stage_clock()
        kernel_alignment_summary = {
            key: alignment[key] for key in
            ("method", "status", "n_available", "n_samples", "max_samples", "include_products", "include_target", "weighted")
        }
        kernel_alignment_summary.update(
            report_path="kernel_alignment.json", elapsed_seconds=alignment_end - alignment_start,
        )
        if alignment["include_target"]:
            kernel_alignment_summary["target_alignment"] = alignment["target_alignment"]
        kernel_alignment_timings.append((alignment_start, alignment_end, "Post-Processing: Kernel Alignment"))
        logger.warning("Kernel alignment: %d unweighted terms on %d/%d training/CV rows; status=%s",
                       len(alignment["terms"]), alignment["n_samples"], alignment["n_available"], alignment["status"])

    time_start_final_evaluation = stage_clock()
    if len(idx_test) > 0:
        y_pred, y_test, test_summary = predict_held_out(
            search_result.best_estimator_, descriptors, target_data, idx_test,
            spec.output.directory, batch_size=spec.execution.prediction_batch_size,
        )

        _, fold_std = postprocess.best_validation_mae_and_fold_std(
            search_result=search_result,
            scoring=scoring,
            ddof=1)

        logger.warning("CV fold SD %.6g", fold_std)
        logger.warning(f"Held-out test MAE : {test_summary['mae']:.6g}")
        logger.warning(f"Held-out test RMSE: {test_summary['rmse']:.6g}")
        if len(test_summary["target_mae"]) > 1:
            for target_index, (target_mae, target_rmse) in enumerate(
                zip(test_summary["target_mae"], test_summary["target_rmse"]),
                start=1,
            ):
                logger.warning(
                    f"Held-out target {target_index} MAE/RMSE: "
                    f"{target_mae:.6g} / {target_rmse:.6g}"
                )


        plot_true, plot_pred = diagnostic_plot_sample(
            y_test, y_pred, max_samples=spec.reporting.plot_max_samples,
        )
        plot_label = (f" ({len(plot_true):,} of {len(y_test):,} held-out rows)"
                      if len(plot_true) < len(y_test) else "")
        postprocess.plot_yy(y_pred=plot_pred, y_true=plot_true, OUTPUT_DIR=spec.output.directory, title_suffix=plot_label)
        postprocess.plot_error_histogram(y_pred=plot_pred, y_true=plot_true, bins=250, OUTPUT_DIR=spec.output.directory, title_suffix=plot_label)

        final = search_result.best_estimator_   # TransformedTargetRegressor
        reg = final.regressor_                  # fitted inner KRR estimator
        model = getattr(reg, "model_", reg)

        if hasattr(model, "dual_coef_"):
            sample_weights = model.dual_coef_   # NumPy, shape (n_train, n_targets)
            np.save(file=f"{spec.output.directory}/sample_weights.npy", arr=sample_weights)
        elif hasattr(model, "dual_coef_tensor_"):
            sample_weights = model.dual_coef_tensor_.detach().cpu().numpy()
            np.save(file=f"{spec.output.directory}/sample_weights.npy", arr=sample_weights)

        np.save(file=f"{spec.output.directory}/fold_val_idx.npy", arr=idx_train_val)
        np.save(file=f"{spec.output.directory}/test_idx.npy", arr=idx_test)
        np.save(file=f"{spec.output.directory}/gammas.npy", arr=search_result.best_params_["regressor__gammas"])
        np.save(file=f"{spec.output.directory}/kernel_weights.npy", arr=search_result.best_params_["regressor__kernel_weights"])
        np.save(file=f"{spec.output.directory}/alpha.npy", arr=search_result.best_params_["regressor__alpha"])

    postprocess.plot_random_search_validation_error(
        search_result,
        scoring=scoring,
        OUTPUT_DIR=spec.output.directory)
    time_end_postprocessing_plots:float = stage_clock()

    kernel_contribution_timings = []
    if spec.reporting.kernel_contributions:
        contribution_bayesian_trials = (
            spec.search.bayesian.trials
            if spec.reporting.contribution_bayesian_trials is None
            else spec.reporting.contribution_bayesian_trials
        )

        _, kernel_contribution_timings = evaluate_kernel_contributions(
            search_result,
            X_train_val,
            y_train_val,
            component_names=names,
            kernel_types=search_result.best_params_.get("regressor__kernel_types", kernel_types),
            kernel_products=products,
            normalizations=normalizations,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            target_normalization=spec.target.normalization,
            smooth_inverse=spec.target.smooth_inverse,
            compute_dtype=spec.execution.dtype,
            scoring=scoring,
            cv=cv,
            search_kwargs={
                "task_couplings": task_couplings,
                "alpha_bounds": spec.search.alpha_bounds,
                "gamma_bounds": spec.search.gamma_bounds,
                "n_iter_stage1": spec.search.random.stage1,
                "n_iter_stage2": spec.search.random.stage2,
                "n_iter_stage3": spec.search.random.stage3,
                "random_state": spec.search.seed if spec.search.seed is not None else spec.seed,
                "n_jobs": spec.execution.n_jobs,
                "random_search_blas_threads": spec.execution.blas_threads,
                "prefix": "regressor__",
                "n_trials_bayesian": contribution_bayesian_trials,
                "bayesian_timeout": spec.search.bayesian.timeout,
                "bayesian_patience": spec.search.bayesian.patience,
                "bayesian_batch_size": spec.search.bayesian.batch_size,
                "use_distance_cache": use_distance_cache,
                "distance_block_size": spec.execution.distance_cache.block_size,
                "distance_dtype": (spec.execution.distance_cache.dtype or spec.execution.dtype),
                "distance_cache_n_jobs": spec.execution.distance_cache.n_jobs,
                "distance_cache_storage": spec.execution.distance_cache.storage,
                "distance_cache_memory_fraction": (
                    spec.execution.distance_cache.memory_fraction
                ),
                "gamma_prior_max_samples": spec.search.gamma_prior_max_samples,
                "cached_scoring_backend": spec.execution.backend,
                "pytorch_device": spec.execution.torch.device,
                "pytorch_devices": spec.execution.torch.devices,
                "pytorch_candidate_batch_size": spec.execution.torch.candidate_batch_size,
                "top_k_fraction": spec.search.top_k_fraction,
                "top_k_min_candidates": spec.search.top_k_min_candidates,
                "history_batch_size": spec.search.history_batch_size,
                "gamma_prior_decades": spec.search.gamma_prior_decades,
                "refine_decades": spec.search.refine_decades,
                "top_k_padding_decades": spec.search.top_k_padding_decades,
                "stage3_weight_concentration": spec.search.stage3_weight_concentration,
                "bayesian_refine_decades": spec.search.bayesian.refine_decades,
                "bayesian_rounds": spec.search.bayesian.rounds,
                "bayesian_recenter": spec.search.bayesian.recenter,
                "bayesian_reuse_observations": spec.search.bayesian.reuse_observations,
                "bayesian_weight_logit_radius": spec.search.bayesian.weight_logit_radius,
                "bayesian_min_delta_absolute": spec.search.bayesian.min_delta_absolute,
                "bayesian_min_delta_relative": spec.search.bayesian.min_delta_relative,
                "sampler_options": spec.search.bayesian.sampler.model_dump(),
            },
            krr_backend=krr_backend,
            nystrom_kwargs={
                "nystrom_n_landmarks": spec.model.nystrom.n_landmarks,
                "nystrom_landmark_selection": spec.model.nystrom.landmark_selection,
                "random_state": spec.seed,
                "nystrom_backend": spec.execution.backend,
                "pytorch_device": spec.execution.torch.device,
                "pytorch_predict_batch_size": spec.execution.torch.predict_batch_size,
                "nystrom_batch_size": spec.model.nystrom.batch_size,
                "nystrom_eigenvalue_floor": spec.model.nystrom.eigenvalue_floor,
            },
            output_dir=spec.output.directory,
            ddof=1,
        )

    time_end_postprocessing:float = perf_counter()

    time_log.info(f"Post-processing completed in {time_dif(time_start_postprocessing, time_end_postprocessing)}.")

    time_f:float = stage_clock()
    time_log.warning(f"CKRR learning stack completed in {time_dif(time_0, time_f)}.")

    training_timings = [
        (time_start_training, time_end_training_preparation, "Training: Input and Estimator Preparation"),
        *search_result.timings,
    ]

    phase_timings = [
        (time_0, time_end_initialization, "Initialization and Config Validation"),
        (time_start_prepare_descriptor, time_end_prepare_target, "Descriptor/Target Preparation"),
        *training_timings,
        (time_start_postprocessing, alignment_start if kernel_alignment_timings else time_start_final_evaluation,
         "Post-Processing: Search Summary"),
        *kernel_alignment_timings,
        (time_start_final_evaluation, time_end_postprocessing_plots, "Post-Processing: Final Model Evaluation"),
        *kernel_contribution_timings,
    ]
    postprocess.runtime_analysis(phase_timings)
    profile_timings = [
        *phase_timings[:2],
        (time_start_prepare_splits, time_end_prepare_splits, "Split Preparation"),
        (time_end_prepare_splits, time_start_training, "Execution Warm-Up"),
        *phase_timings[2:],
    ]
    phase_profile = {
        "started_unix_seconds": started_unix,
        "process_cpu_seconds": cpu_ticks[time_f] - cpu_ticks[time_0],
        "training_process_cpu_seconds": cpu_ticks[time_end_training] - cpu_ticks[time_start_training],
        "phases": {
            label: {"start_offset_seconds": start - time_0, "wall_seconds": end - start,
                    "process_cpu_seconds": cpu_ticks[end] - cpu_ticks[start]}
            for start, end, label in profile_timings if start in cpu_ticks and end in cpu_ticks
        },
    }

    from run_artifacts import save_run_metrics
    save_run_metrics(
        spec, search_result, cv, idx_train_val, idx_test, y_train_val,
        test_summary, elapsed_seconds=time_f - time_0,
        training_seconds=time_end_training - time_start_training,
        target_names=target.column_names,
        warmup=warmup,
        kernel_alignment=kernel_alignment_summary,
        stage_timings={label: end - start for start, end, label in training_timings},
        phase_profile=phase_profile,
    )


def run(configuration):
    """Validate and record one run, then execute it with no shared configuration state."""
    from secrets import randbits
    from run_config import RunExecution, write_immutable

    configuration.validate()
    resolved = configuration.resolved()
    if resolved.spec.seed is None:
        resolved = resolved.with_overrides({"seed": randbits(32)})
    output = Path(resolved.spec.output.directory)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".run.lock"
    with lock.open("x") as handle:
        import os
        handle.write(f"pid={os.getpid()}\n")
    root = logging.getLogger()
    previous_level = root.level
    previous_handlers = list(root.handlers)
    try:
        existing = [path for path in output.iterdir() if path != lock]
        if existing and not resolved.spec.output.overwrite:
            raise FileExistsError(f"Output directory is not empty: {output}; choose a new directory or set output.overwrite.")
        write_immutable(output / "resolved_config.json", resolved.canonical_json())
        write_immutable(output / "resolved_config.sha256", resolved.sha256() + "\n")
        configure_logging(resolved.spec.verbosity, log_path=output / "run.log")
        try:
            from composite_krr.cv_memory import using
            with using(resolved.spec.execution.distance_cache.memory_options or (),
                       resolved.spec.reporting.memory_profile, resolved.spec.execution.torch.device,
                       resident_cache_gib=resolved.spec.execution.distance_cache.resident_cache_gib):
                _execute(resolved.spec)
        except Exception:
            logging.getLogger("CKRR").exception("Run failed.")
            raise
        return RunExecution(0, output, resolved.sha256())
    finally:
        for handler in list(root.handlers):
            if handler not in previous_handlers:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(previous_level)
        lock.unlink()
