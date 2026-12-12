"""Scorer conventions, validation fold statistics and regression diagnostics."""
import csv
import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from composite_krr.data.target_arrays import as_target_matrix

logger = logging.getLogger("post-processing")

def best_validation_mae_and_fold_std(
    search_result,
    scoring,
    ddof: int = 0,
) -> tuple[float, float]:
    """
    Return the mean validation error and fold standard deviation for the
    final selected hyperparameters.

    With sklearn's ``neg_mean_absolute_error`` scorer, the returned mean is
    the best validation MAE.
    """
    fold_errors = best_validation_fold_errors(search_result, scoring=scoring)
    finite_errors = fold_errors[np.isfinite(fold_errors)]

    if finite_errors.size == 0:
        raise ValueError("No finite validation fold errors are available.")

    mean_error = float(np.mean(finite_errors))
    if finite_errors.size <= ddof:
        fold_std = np.nan
    else:
        fold_std = float(np.std(finite_errors, ddof=ddof))

    return mean_error, fold_std


def best_validation_fold_errors(search_result, *, scoring) -> NDArray:
    """Return per-fold validation errors for the final selected hyperparameters."""
    final_stage = getattr(search_result, "final_stage", search_result)

    best_split_scores = getattr(final_stage, "best_split_scores_", None)
    if best_split_scores is not None:
        split_scores = np.asarray(best_split_scores, dtype=float)
        if split_scores.size > 0:
            return np.asarray(
                [
                    validation_error_from_score(float(score), scoring)
                    for score in split_scores
                ],
                dtype=float,
            )

    cv_results = getattr(final_stage, "cv_results_", None)
    if cv_results is None:
        raise ValueError(
            "Search result does not expose per-fold CV scores. Expected "
            "`best_split_scores_` or `cv_results_` with split test scores."
        )

    best_index = int(
        getattr(
            final_stage,
            "best_index_",
            np.argmax(np.asarray(cv_results["mean_test_score"], dtype=float)),
        )
    )
    split_scores = np.asarray(
        [
            cv_results[key][best_index]
            for key in _sorted_split_score_keys(cv_results)
        ],
        dtype=float,
    )

    return np.asarray(
        [
            validation_error_from_score(float(score), scoring)
            for score in split_scores
        ],
        dtype=float,
    )


def summarize_kernel_contribution_results(
    full_result,
    *,
    single_kernel_results: dict[str, object],
    leave_one_out_results: dict[str, object],
    scoring,
    output_dir: str | None = None,
    ddof: int = 1,
) -> list[dict]:
    full_errors = best_validation_fold_errors(full_result, scoring=scoring)
    full_mean, full_std = _mean_std_finite(full_errors, ddof=ddof)
    metric_label = validation_metric_label(scoring).lower()
    rows = []

    for kernel_name, single_result in single_kernel_results.items():
        single_errors = best_validation_fold_errors(single_result, scoring=scoring)
        single_mean, single_std = _mean_std_finite(single_errors, ddof=ddof)

        drop_result = leave_one_out_results.get(kernel_name)
        if drop_result is None:
            drop_errors = np.full_like(full_errors, np.nan, dtype=float)
            drop_mean = np.nan
            drop_std = np.nan
            paired_delta = np.full_like(full_errors, np.nan, dtype=float)
        else:
            drop_errors = best_validation_fold_errors(drop_result, scoring=scoring)
            drop_mean, drop_std = _mean_std_finite(drop_errors, ddof=ddof)
            paired_delta = _paired_fold_delta(
                drop_errors,
                full_errors,
                kernel_name=kernel_name,
            )

        delta_mean, delta_std = _mean_std_finite(paired_delta, ddof=ddof)
        finite_delta = paired_delta[np.isfinite(paired_delta)]
        fold_wins = int(np.count_nonzero(finite_delta > 0.0))
        n_folds = int(finite_delta.size)

        rows.append(
            {
                "kernel": kernel_name,
                "full_validation_error": full_mean,
                "full_fold_std": full_std,
                "single_validation_error": single_mean,
                "single_fold_std": single_std,
                "single_minus_full": single_mean - full_mean,
                "drop_validation_error": drop_mean,
                "drop_fold_std": drop_std,
                "drop_minus_full": drop_mean - full_mean,
                "drop_fold_delta_mean": delta_mean,
                "drop_fold_delta_std": delta_std,
                "drop_fold_wins": fold_wins,
                "n_folds": n_folds,
            }
        )

    logger.warning("KERNEL CONTRIBUTION SUMMARY")
    logger.warning(f"Full model {metric_label}: {full_mean:.6g} ± {full_std:.6g}")
    for row in rows:
        logger.warning(
            f"{row['kernel']}: single {metric_label} "
            f"{row['single_validation_error']:.6g}; drop-one {metric_label} "
            f"{row['drop_validation_error']:.6g}; contribution "
            f"{row['drop_minus_full']:+.6g}; fold wins "
            f"{row['drop_fold_wins']}/{row['n_folds']}"
        )

    if output_dir is not None:
        _write_kernel_contribution_csv(rows, output_dir)

    return rows


def _paired_fold_delta(drop_errors, full_errors, *, kernel_name: str) -> NDArray:
    drop_errors = np.asarray(drop_errors, dtype=float)
    full_errors = np.asarray(full_errors, dtype=float)
    if drop_errors.shape != full_errors.shape:
        raise ValueError(
            f"Cannot compute paired fold deltas for {kernel_name}: "
            f"drop-one fold errors have shape {drop_errors.shape}, "
            f"full fold errors have shape {full_errors.shape}."
        )

    return drop_errors - full_errors


def _mean_std_finite(values, *, ddof: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return np.nan, np.nan

    mean = float(np.mean(finite_values))
    if finite_values.size <= ddof:
        std = np.nan
    else:
        std = float(np.std(finite_values, ddof=ddof))

    return mean, std


def _write_kernel_contribution_csv(rows: list[dict], output_dir: str) -> None:
    output_path = Path(output_dir) / "kernel-contributions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "kernel",
        "full_validation_error",
        "full_fold_std",
        "single_validation_error",
        "single_fold_std",
        "single_minus_full",
        "drop_validation_error",
        "drop_fold_std",
        "drop_minus_full",
        "drop_fold_delta_mean",
        "drop_fold_delta_std",
        "drop_fold_wins",
        "n_folds",
    ]

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sorted_split_score_keys(cv_results: dict) -> list[str]:
    split_keys = [
        key
        for key in cv_results
        if key.startswith("split") and key.endswith("_test_score")
    ]
    if not split_keys:
        raise ValueError("CV results do not include per-fold split test scores.")

    def split_index(key: str) -> int:
        index = key.removesuffix("_test_score").removeprefix("split")
        if not index.isdecimal():
            raise ValueError(f"Unexpected split score key: {key}")
        return int(index)

    return sorted(split_keys, key=split_index)


def validation_error_from_score(score: float, scoring) -> float:
    if _is_negative_error_scorer(scoring):
        return -score
    return score


def validation_metric_label(scoring) -> str:
    if _is_negative_error_scorer(scoring):
        return "Validation error"
    return "Validation score"


def _is_negative_error_scorer(scoring) -> bool:
    return ((isinstance(scoring, str) and scoring.startswith("neg_"))
            or getattr(scoring, "_sign", 1) == -1)


def runtime_analysis(start_end_list:list[tuple[float, float, str]]) -> None:
    if not logger.isEnabledFor(logging.DEBUG):
        return
    dts = []
    for segment in start_end_list:
        dts.append(segment[1] - segment[0])

    total_time:float = sum(dts)
    percents = [100*dt/total_time for dt in dts]

    logger.debug("RUNTIME BREAKDOWN")
    for i in range(len(start_end_list)):
        logger.debug(f"{percents[i]:05.2f}%: {start_end_list[i][2]}")


def regression_error_summary(y_true: NDArray, y_pred: NDArray) -> dict:
    y_true_matrix = as_target_matrix(y_true, dtype=float)
    y_pred_matrix = as_target_matrix(y_pred, dtype=float)
    if y_true_matrix.shape != y_pred_matrix.shape:
        raise ValueError(
            "y_true and y_pred must have matching target shapes, got "
            f"{y_true_matrix.shape} and {y_pred_matrix.shape}."
        )

    error = y_pred_matrix - y_true_matrix
    abs_error = np.abs(error)
    squared_error = error * error
    target_rmse = np.sqrt(np.mean(squared_error, axis=0))
    return {
        "mae": float(np.mean(abs_error)),
        "mae_std": float(np.std(abs_error)),
        "rmse": float(np.mean(target_rmse)),
        "target_mae": np.mean(abs_error, axis=0),
        "target_rmse": target_rmse,
    }
