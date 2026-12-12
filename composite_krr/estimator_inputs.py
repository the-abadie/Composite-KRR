"""Compatibility imports for the original estimator helpers."""
from composite_krr.data.blocks import (
    prepare_blocks as prepare_blocks,
    unpack_sample_matrix as unpack_sample_matrix,
)
from composite_krr.estimators.inputs import (
    normalize_compute_backend as normalize_compute_backend,
    resolve_kernel_hyperparameters as resolve_kernel_hyperparameters,
    resolve_sequence as resolve_sequence,
    validate_candidate_arrays as validate_candidate_arrays,
)
