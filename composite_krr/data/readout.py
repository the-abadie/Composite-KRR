"""Training-only elemental references and row-wise extensive target readouts.

The descriptor reference block is read before feature preprocessing. Its size
column is never included in the elemental least-squares design. All kernels
and their feature inputs remain unchanged.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.compose import TransformedTargetRegressor

from composite_krr.data.target_arrays import as_target_matrix


def reference_block(X, names, settings):
    index = list(names).index(settings["descriptor"])
    block = np.stack(np.asarray(X, dtype=object)[:, index]).astype(float)
    if block.ndim != 2 or not np.isfinite(block).all():
        raise ValueError("Readout reference block must be a finite matrix")
    column = settings.get("size_column", 0)
    if column >= block.shape[1]:
        raise ValueError("Readout size_column is outside the reference block")
    size = block[:, column:column + 1]
    if np.any(size <= 0) or not np.array_equal(size, np.rint(size)):
        raise ValueError("Readout sizes must be positive integer atom counts")
    counts = np.delete(block, column, axis=1)
    mode = settings.get("elemental_baseline", "none")
    if mode != "none":
        if not counts.shape[1] or np.any(counts < 0):
            raise ValueError("Elemental reference coordinates must be nonnegative")
        if mode == "fractions":
            counts = counts * size
        if not np.allclose(counts.sum(axis=1, keepdims=True), size, rtol=1e-10, atol=1e-8):
            raise ValueError("Elemental counts must sum to the supplied atom count")
        if not np.allclose(counts, np.rint(counts), rtol=1e-10, atol=1e-8):
            raise ValueError("Elemental reference counts must be integral")
    return size, counts


@dataclass
class FittedReadout:
    settings: dict
    names: tuple
    coefficients: object = None
    rank: object = None

    @classmethod
    def fit(cls, X, y, names, settings):
        settings = dict(settings)
        _, counts = reference_block(X, names, settings)
        coefficients = rank = None
        if settings.get("elemental_baseline", "none") != "none":
            # Through-origin SVD least squares: no redundant N column/intercept,
            # no element references inferred from validation or test labels.
            coefficients, _, rank, _ = np.linalg.lstsq(
                counts, as_target_matrix(y, dtype=float), rcond=None
            )
        return cls(settings, tuple(names), coefficients, rank)

    def context(self, X):
        size, counts = reference_block(X, self.names, self.settings)
        scale = size if self.settings.get("per_atom", False) else np.ones_like(size)
        baseline = (np.zeros_like(size) if self.coefficients is None
                    else counts @ self.coefficients)
        return scale, baseline

    def transform(self, X, y):
        scale, baseline = self.context(X)
        return (as_target_matrix(y, dtype=float) - baseline) / scale

    def inverse(self, X, values):
        scale, baseline = self.context(X)
        return as_target_matrix(values, dtype=float) * scale + baseline

    def record(self):
        return dict(settings=self.settings, order="subtract elemental reference; divide by N; fit target preprocessor",
                    fit_scope="training rows only; independently refitted inside every CV fold",
                    baseline_fit=(None if self.coefficients is None else
                                  "through-origin SVD least squares; N column excluded; no intercept"),
                    baseline_rank=None if self.rank is None else int(self.rank),
                    baseline_coefficients=None if self.coefficients is None else self.coefficients.tolist(),
                    predictions="inverse target preprocessor; multiply by N if enabled; add elemental reference",
                    kernels_changed=False, exact_fragment_additivity_enforced=False)


class ReadoutInverse:
    """Fold-specific inverse with validation geometry and a training-fitted scaler."""
    def __init__(self, transformer, scale, baseline, fitted_readout_record=None, training_sd=None):
        self.training_sd = training_sd
        self.transformer, self.scale, self.baseline = transformer, scale, baseline
        self.fitted_readout_record = fitted_readout_record

    def inverse_transform(self, values):
        values = as_target_matrix(values, dtype=float)
        if self.transformer is not None:
            values = self.transformer.inverse_transform(values)
        return values * self.scale + self.baseline

    def transform(self, values):
        values = (as_target_matrix(values, dtype=float) - self.baseline) / self.scale
        return values if self.transformer is None else self.transformer.transform(values)


class ExtensiveTargetRegressor(TransformedTargetRegressor):
    """Original-unit sklearn predictions with a fold-fitted extensive readout."""
    def __init__(self, regressor=None, transformer=None, readout=None):
        super().__init__(regressor=regressor, transformer=transformer)
        self.readout = readout

    def fit(self, X, y, **fit_params):
        self.readout_ = FittedReadout.fit(X, y, self.regressor.names, self.readout)
        self.readout_target_ndim_ = np.asarray(y).ndim
        transformed = self.readout_.transform(X, y)
        if self.readout_target_ndim_ == 1:
            transformed = transformed.ravel()
        return super().fit(X, transformed, **fit_params)

    def predict(self, X, **predict_params):
        values = self.readout_.inverse(X, super().predict(X, **predict_params))
        return values.ravel() if self.readout_target_ndim_ == 1 else values


def save_cv_readouts(cache, output_dir):
    """Retain actual cached fold references/scalers before distances are freed."""
    import hashlib
    import json
    from pathlib import Path

    from composite_krr.config.resolution import write_immutable
    from composite_krr.reporting.artifacts import fitted_target_record

    rows = []
    for fold in cache.folds:
        inverse = fold.target_transformer
        rows.append(dict(fold_id=fold.fold_id,
            train_indices_sha256=hashlib.sha256(np.asarray(fold.train_indices, dtype='<i8').tobytes()).hexdigest(),
            validation_indices_sha256=hashlib.sha256(np.asarray(fold.validation_indices, dtype='<i8').tobytes()).hexdigest(),
            n_train=len(fold.train_indices), n_validation=len(fold.validation_indices),
            readout=inverse.fitted_readout_record,
            target_preprocessor=(None if inverse.transformer is None else fitted_target_record(inverse.transformer))))
    write_immutable(Path(output_dir)/'target_readout_cv.json', json.dumps(dict(
        index_space="local positions in fold_val_idx.npy; held-out rows excluded",
        folds=rows), indent=2, allow_nan=False)+'\n')
