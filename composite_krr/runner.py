"""Scientific workflow driven by a validated RunConfig object."""
import logging
import random
from pathlib import Path
from time import perf_counter

import numpy as np

import composite_krr.data.preprocessing as preprocess
import composite_krr.data.splits as preparation
from composite_krr.backends.warmup import warm_up_execution
from composite_krr.cv.target_scoring import make_target_scorer
from composite_krr.data.descriptors import CompositeDescriptor
from composite_krr.data.targets import Target
from composite_krr.estimators.factory import (
    make_run_estimator,
)
from composite_krr.provenance import engine_identity
from composite_krr.reporting import metrics, plots
from composite_krr.reporting.contributions import (
    report_contributions,
)
from composite_krr.reporting.evaluation import evaluate_held_out, report_alignment
from composite_krr.reporting.logging_utils import configure_logging, time_dif
from composite_krr.reporting.timing import RunTimer
from composite_krr.search.options import fit_search

logger = logging.getLogger("CKRR")
time_log = logging.getLogger("timing")


def _load_inputs(spec, names, normalizations):
    paths = [d.path for d in spec.descriptors]
    target_label = spec.target.name
    if not target_label or target_label == "target":
        target_label = Path(spec.target.path).stem
    logger.info("%s | seed %s | %d blocks | %s %s | %s",
                target_label, spec.seed, len(names), spec.execution.backend,
                spec.execution.dtype, spec.target.normalization)
    descriptor_start = perf_counter()
    descriptors = CompositeDescriptor(
        names=names, paths=paths, normalizations=normalizations,
        archive_keys=[d.archive_key for d in spec.descriptors],
    )
    descriptors.load_descriptor_blocks()
    time_log.debug("Descriptor prepared in %s.", time_dif(descriptor_start, perf_counter()))
    time_start_prepare_target = perf_counter()
    target = Target(name=spec.target.name, path=Path(spec.target.path), normalization=spec.target.normalization)
    target_data = (target.load_target_from_npz() if Path(spec.target.path).suffix.lower() == ".npz"
                   else target.load_target_from_npy())

    preparation.validate_descriptor_target_lengths(descriptors.blocks, target_data)
    time_log.debug("Target prepared in %s.", time_dif(time_start_prepare_target, perf_counter()))
    return descriptors, target_data, target.column_names


def _execute(spec, *, identity):
    timer = RunTimer()
    stage_clock = timer.tick
    time_0 = timer.start
    names = [d.id for d in spec.descriptors]
    normalizations = [preprocess.descriptor_preprocessing(d) for d in spec.descriptors]
    products = [[names.index(name) for name in factors] for factors in spec.kernel_products]
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    time_end_initialization = stage_clock()

    time_start_prepare_descriptor = stage_clock()
    descriptors, target_data, target_names = _load_inputs(spec, names, normalizations)
    time_end_prepare_target = stage_clock()
    time_start_prepare_splits = stage_clock()
    idx_train_val, idx_test, cv = preparation.prepare_splits(
        spec.split, target_data, seed=spec.seed, rng=rng,
    )

    time_end_prepare_splits = stage_clock()

    time_log.debug(f"Splits prepared in {time_dif(time_start_prepare_splits, time_end_prepare_splits)}.")

    logger.info("%d training/CV rows | %d folds | %d held out",
                len(idx_train_val), cv.get_n_splits(), len(idx_test))
    warmup = warm_up_execution(spec.execution)
    time_log.debug("Execution warm-up: %s", warmup)
    if warmup["devices"]:
        time_log.info("Warm-up on %s in %.2f s", ", ".join(warmup["devices"]), warmup["seconds"])
    time_start_training = stage_clock()

    X_train_val = preprocess.descriptor_blocks_to_sample_matrix(descriptors, idx_train_val)
    y_train_val = target_data[idx_train_val]

    estimator = make_run_estimator(spec, names, products, normalizations)
    scoring = make_target_scorer(spec.search.scoring, spec.search.target_space)
    if not spec.execution.distance_cache.enabled and spec.model.backend == "nystrom":
        logger.warning(
            "Nyström backend is running without landmark distance caching; "
            "hyperparameter search will refit every candidate/fold through sklearn."
        )

    time_end_training_preparation = stage_clock()
    search_result = fit_search(spec, estimator, X_train_val, y_train_val, cv, scoring, stage_clock)
    from composite_krr.cv.memory import mark
    mark("evaluation")
    time_end_training = stage_clock()

    time_log.info(f"Training completed in {time_dif(time_start_training, time_end_training)}.")

    time_start_postprocessing = stage_clock()
    best_cv_score = search_result.best_score_
    if metrics._is_negative_error_scorer(scoring):
        best_cv_score = -best_cv_score

    metric = {"neg_mean_absolute_error": "MAE", "neg_root_mean_squared_error": "RMSE"}.get(
        spec.search.scoring, spec.search.scoring.removeprefix("neg_"))
    logger.warning("Best CV %s (%s) %.7g", metric, spec.search.target_space, best_cv_score)
    logger.debug(f"Best hyperparameters: {search_result.best_params_}")

    kernel_alignment_summary, kernel_alignment_timings = report_alignment(
        spec, search_result, X_train_val, y_train_val, idx_train_val, target_names, stage_clock,
    )
    time_start_final_evaluation = stage_clock()
    test_summary = evaluate_held_out(
        spec, search_result, scoring, descriptors, target_data, idx_train_val, idx_test,
    )

    if spec.reporting.render_plots:
        plots.plot_random_search_validation_error(
            search_result,
            scoring=scoring,
            OUTPUT_DIR=spec.output.directory)
    time_end_postprocessing_plots = stage_clock()

    kernel_contribution_timings = report_contributions(
        spec, search_result, X_train_val, y_train_val, cv, scoring, products, normalizations,
    )
    time_end_postprocessing = perf_counter()

    time_log.info(f"Post-processing completed in {time_dif(time_start_postprocessing, time_end_postprocessing)}.")

    time_f = stage_clock()
    time_log.warning(f"CKRR learning stack completed in {time_dif(time_0, time_f)}.")

    training_timings = [
        (time_start_training, time_end_training_preparation, "Training: Input and Estimator Preparation"),
        *search_result.timings,
    ]

    phase_timings = [
        (time_0, time_end_initialization, "Initialization and Config Validation"),
        (time_start_prepare_descriptor, time_end_prepare_target, "Descriptor/Target Preparation"),
        *training_timings,
        (time_start_postprocessing, kernel_alignment_timings[0][0] if kernel_alignment_timings else time_start_final_evaluation,
         "Post-Processing: Search Summary"),
        *kernel_alignment_timings,
        (time_start_final_evaluation, time_end_postprocessing_plots, "Post-Processing: Final Model Evaluation"),
        *kernel_contribution_timings,
    ]
    metrics.runtime_analysis(phase_timings)
    profile_timings = [
        *phase_timings[:2],
        (time_start_prepare_splits, time_end_prepare_splits, "Split Preparation"),
        (time_end_prepare_splits, time_start_training, "Execution Warm-Up"),
        *phase_timings[2:],
    ]
    phase_profile = timer.profile(profile_timings, time_start_training, time_end_training, time_f)
    from composite_krr.reporting.artifacts import save_run_metrics
    save_run_metrics(
        spec, search_result, cv, idx_train_val, idx_test, y_train_val,
        test_summary, elapsed_seconds=time_f - time_0,
        identity=identity,
        training_seconds=time_end_training - time_start_training,
        target_names=target_names,
        warmup=warmup,
        kernel_alignment=kernel_alignment_summary,
        stage_timings={label: end - start for start, end, label in training_timings},
        phase_profile=phase_profile,
    )


def run(configuration):
    """Validate and record one run, then execute it with no shared configuration state."""
    from secrets import randbits

    from composite_krr.execution import RunExecution, write_immutable

    configuration.validate()
    resolved = configuration.resolved()
    if resolved.spec.seed is None:
        resolved = resolved.with_overrides({"seed": randbits(32)})
    identity = engine_identity(resolved.spec.template_preset)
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
            from composite_krr.cv.memory import using
            with using(resolved.spec.execution.distance_cache.memory_options or (),
                       resolved.spec.reporting.memory_profile, resolved.spec.execution.torch.device,
                       resident_cache_gib=resolved.spec.execution.distance_cache.resident_cache_gib):
                _execute(resolved.spec, identity=identity)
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
