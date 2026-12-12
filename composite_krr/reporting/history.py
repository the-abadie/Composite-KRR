"""Search history and improvement logging without plot dependencies."""

import numpy as np
from sklearn.model_selection import RandomizedSearchCV

from .metrics import validation_error_from_score, validation_metric_label


def attach_random_search_history(search: RandomizedSearchCV, *, scoring) -> None:
    cv_results = search.cv_results_
    best_score = -np.inf
    best_validation_error = np.inf
    history = []
    improvements = []

    for index, params in enumerate(cv_results["params"], start=1):
        result_index = index - 1
        mean_test_score = float(cv_results["mean_test_score"][result_index])
        std_test_score = float(cv_results["std_test_score"][result_index])
        validation_error = validation_error_from_score(mean_test_score, scoring)
        improved = mean_test_score > best_score

        if improved:
            best_score = mean_test_score
            best_validation_error = validation_error

        record = {
            "iteration": index,
            "mean_test_score": mean_test_score,
            "std_test_score": std_test_score,
            "validation_error": validation_error,
            "best_mean_test_score": best_score,
            "best_validation_error": best_validation_error,
            "improved": improved,
            "params": params,
        }
        history.append(record)

        if improved:
            improvements.append(record)

    search.search_history_ = history
    search.improvement_history_ = improvements


def combined_random_search_history(stages) -> list[dict]:
    combined = []
    iteration_offset = 0

    for stage_index, search in enumerate(stages, start=1):
        stage_name = getattr(search, "stage_name", f"Stage {stage_index}")
        history = getattr(search, "search_history_", [])

        for record in history:
            stage_iteration = record["iteration"]
            combined_record = dict(record)
            combined_record["stage_improved"] = combined_record["improved"]
            combined_record["stage"] = stage_name
            combined_record["stage_iteration"] = stage_iteration
            combined_record["iteration"] = iteration_offset + stage_iteration
            combined.append(combined_record)

        iteration_offset += len(history)

    best_score = -np.inf
    best_validation_error = np.inf
    for record in combined:
        improved = record["mean_test_score"] > best_score
        if improved:
            best_score = record["mean_test_score"]
            best_validation_error = record["validation_error"]

        record["improved"] = improved
        record["best_mean_test_score"] = best_score
        record["best_validation_error"] = best_validation_error

    return combined


def offset_bayesian_search_history(
    history: list[dict],
    *,
    iteration_offset: int,
    initial_best_score: float = -np.inf,
    initial_best_validation_error: float = np.inf,
    stage_name: str = "Bayesian",
) -> list[dict]:
    offset_history = []
    best_score = initial_best_score
    best_validation_error = initial_best_validation_error

    for record in history:
        stage_iteration = record["iteration"]
        offset_record = dict(record)
        offset_record["stage_improved"] = offset_record["improved"]
        offset_record["stage"] = stage_name
        offset_record["stage_iteration"] = stage_iteration
        offset_record["iteration"] = iteration_offset + stage_iteration
        improved = offset_record["mean_test_score"] > best_score
        if improved:
            best_score = offset_record["mean_test_score"]
            best_validation_error = offset_record["validation_error"]

        offset_record["improved"] = improved
        offset_record["best_mean_test_score"] = best_score
        offset_record["best_validation_error"] = best_validation_error
        offset_history.append(offset_record)

    return offset_history


def bayesian_search_history(study, *, scoring) -> list[dict]:
    best_score = -np.inf
    best_validation_error = np.inf
    history = []

    for trial in study.trials:
        if trial.user_attrs.get('reused_observation', False):
            continue
        if trial.value is None:
            continue

        mean_test_score = float(trial.value)
        split_scores = np.asarray(
            trial.user_attrs.get("split_scores", []),
            dtype=float,
        )
        std_test_score = (
            float(np.std(split_scores))
            if split_scores.size > 0 and np.all(np.isfinite(split_scores))
            else np.nan
        )
        validation_error = validation_error_from_score(mean_test_score, scoring)
        improved = mean_test_score > best_score

        if improved:
            best_score = mean_test_score
            best_validation_error = validation_error

        history.append(
            {
                "iteration": len(history) + 1,
                "mean_test_score": mean_test_score,
                "std_test_score": std_test_score,
                "validation_error": validation_error,
                "best_mean_test_score": best_score,
                "best_validation_error": best_validation_error,
                "improved": improved,
                "params": dict(trial.params),
            }
        )

    return history


def log_random_search_improvements(search_result, *, scoring, logger) -> None:
    metric_label = validation_metric_label(scoring).lower()
    for record in search_result.random_search_improvements_:
        logger.debug(
            "Random search improved at iteration "
            f"{record['iteration']} ({record['stage']} iteration "
            f"{record['stage_iteration']}): best {metric_label} "
            f"{record['best_validation_error']:.6g} "
            f"(score {record['best_mean_test_score']:.6g})"
        )
