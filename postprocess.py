"""Compatibility imports. New code uses composite_krr.reporting."""

from composite_krr.reporting.history import (
    attach_random_search_history as attach_random_search_history,
    bayesian_search_history as bayesian_search_history,
    combined_random_search_history as combined_random_search_history,
    log_random_search_improvements as log_random_search_improvements,
    offset_bayesian_search_history as offset_bayesian_search_history,
)
from composite_krr.reporting.metrics import (
    _is_negative_error_scorer as _is_negative_error_scorer,
    _mean_std_finite as _mean_std_finite,
    _paired_fold_delta as _paired_fold_delta,
    _sorted_split_score_keys as _sorted_split_score_keys,
    _write_kernel_contribution_csv as _write_kernel_contribution_csv,
    best_validation_fold_errors as best_validation_fold_errors,
    best_validation_mae_and_fold_std as best_validation_mae_and_fold_std,
    regression_error_summary as regression_error_summary,
    runtime_analysis as runtime_analysis,
    summarize_kernel_contribution_results as summarize_kernel_contribution_results,
    validation_error_from_score as validation_error_from_score,
    validation_metric_label as validation_metric_label,
)
from composite_krr.reporting.plots import (
    _add_stage_label as _add_stage_label,
    _annotate_stage_boundaries as _annotate_stage_boundaries,
    plot_error_histogram as plot_error_histogram,
    plot_random_search_validation_error as plot_random_search_validation_error,
    plot_yy as plot_yy,
)
