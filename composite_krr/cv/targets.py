"""Score held-out fold predictions and handle fitted target transformers."""
import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import get_scorer

from composite_krr.data.target_arrays import (
    align_targets_for_scoring,
    as_target_matrix,
)


class _PredictionOnlyRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, y_pred: NDArray):
        self.y_pred = np.asarray(y_pred)

    def predict(self, X):
        return self.y_pred


def score_predictions(y_true, y_pred, scoring, *, target_transformer=None) -> float:
    # A power-transform inverse can be undefined for a candidate's predictions.
    # Keep that candidate ineligible without clipping its scientific predictions.
    if not np.isfinite(y_pred).all():
        return float("nan")
    from composite_krr.cv.target_scoring import TransformedTargetScorer
    if isinstance(scoring, TransformedTargetScorer):
        return scoring.score_predictions(y_true, y_pred, target_transformer)
    y_true_aligned, y_pred_aligned = align_targets_for_scoring(y_true, y_pred)
    if isinstance(scoring, str):
        if scoring == "neg_mean_absolute_error" and np.isfinite(y_true_aligned).all():
            # Match sklearn's uniform average over outputs, including multi-target fits.
            per_target = np.mean(np.abs(y_pred_aligned - y_true_aligned), axis=0)
            return -float(np.mean(per_target))
        scorer = get_scorer(scoring)
    else:
        scorer = scoring

    estimator = _PredictionOnlyRegressor(y_pred_aligned)
    X_dummy = np.zeros((len(y_true_aligned), 1), dtype=float)
    return float(scorer(estimator, X_dummy, y_true_aligned))


def fit_target_transformer(transformer, y):
    y = as_target_matrix(y, dtype=float)
    if transformer is None:
        return None, y

    fitted = clone(transformer)
    y_transformed = fitted.fit_transform(y)
    return fitted, as_target_matrix(y_transformed, dtype=float)


def inverse_transform_target(transformer, y):
    y = as_target_matrix(y, dtype=float)
    if transformer is None:
        return y

    return as_target_matrix(transformer.inverse_transform(y), dtype=float)


def extract_regressor(estimator):
    return getattr(estimator, "regressor", estimator)


def extract_target_transformer(estimator):
    return getattr(estimator, "transformer", None)
