"""Training-only diagnostics and final held-out predictions."""
import logging

import numpy as np

from . import metrics, plots
from .streaming import diagnostic_plot_sample, predict_held_out


def report_alignment(spec, search_result, X_train_val, y_train_val, idx_train_val, target_names, stage_clock):
    """Run diagnostics only on the training and validation pool."""
    logger = logging.getLogger("CKRR")
    kernel_alignment_summary = None
    kernel_alignment_timings = []
    if spec.reporting.kernel_alignment.enabled:
        from composite_krr.reporting.alignment import analyze_kernel_alignment
        alignment_start = stage_clock()
        alignment = analyze_kernel_alignment(
            search_result.best_estimator_, X_train_val,
            sample_indices=idx_train_val,
            max_samples=spec.reporting.kernel_alignment.max_samples,
            include_products=spec.reporting.kernel_alignment.include_products,
            include_target=spec.reporting.kernel_alignment.include_target,
            y=y_train_val if spec.reporting.kernel_alignment.include_target else None,
            target_space=spec.reporting.kernel_alignment.target_space,
            target_names=target_names,
            random_state=spec.seed, output_dir=spec.output.directory,
            render_plots=spec.reporting.render_plots,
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
    return kernel_alignment_summary, kernel_alignment_timings


def evaluate_held_out(spec, search_result, scoring, descriptors, target_data, idx_train_val, idx_test):
    """Evaluate once and persist the prediction diagnostics and fitted parameters."""
    logger = logging.getLogger("CKRR")
    y_pred, y_test, test_summary = predict_held_out(
        search_result.best_estimator_, descriptors, target_data, idx_test,
        spec.output.directory, batch_size=spec.execution.prediction_batch_size,
    )

    _, fold_std = metrics.best_validation_mae_and_fold_std(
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

    if spec.reporting.render_plots:
        plot_true, plot_pred = diagnostic_plot_sample(
            y_test, y_pred, max_samples=spec.reporting.plot_max_samples,
        )
        plot_label = (f" ({len(plot_true):,} of {len(y_test):,} held-out rows)"
                      if len(plot_true) < len(y_test) else "")
        plots.plot_yy(y_pred=plot_pred, y_true=plot_true, OUTPUT_DIR=spec.output.directory, title_suffix=plot_label)
        plots.plot_error_histogram(y_pred=plot_pred, y_true=plot_true, bins=250, OUTPUT_DIR=spec.output.directory, title_suffix=plot_label)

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
    return test_summary
