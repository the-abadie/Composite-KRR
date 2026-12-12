"""Unpack descriptor matrices and validate the sample axis for exact solvers."""
import numpy as np
from numpy.typing import NDArray


def unpack_sample_matrix(X, dtype: np.dtype | type | str = np.float64) -> list[NDArray]:
    X = np.asarray(X, dtype=object)
    dtype = np.dtype(dtype)
    if X.ndim != 2:
        raise ValueError(
            "Expected X with shape (n_samples, n_descriptors), "
            f"got {X.shape}."
        )
    if X.shape[0] == 0:
        raise ValueError("X must contain at least one sample.")
    if X.shape[1] == 0:
        raise ValueError("X must contain at least one descriptor block.")

    blocks = []
    for block_id in range(X.shape[1]):
        block = np.stack(X[:, block_id]).astype(dtype, copy=False)
        blocks.append(block.reshape(X.shape[0], -1))

    return blocks


def prepare_blocks(X_blocks, components, *, dtype, n_samples=None) -> list[NDArray]:
    """Check the common sample axis before flattening each block for exact KRR."""
    if X_blocks is None:
        raise ValueError("X_blocks must be a sequence of descriptor blocks.")

    X_blocks = list(X_blocks)
    if len(X_blocks) != len(components):
        raise ValueError(
            f"Expected {len(components)} descriptor blocks, "
            f"got {len(X_blocks)}."
        )
    if not X_blocks:
        raise ValueError("At least one descriptor block is required.")

    prepared_blocks = []
    expected_n_samples = n_samples

    for component, X in zip(components, X_blocks):
        X = np.asarray(X, dtype=dtype)
        if X.ndim == 0:
            raise ValueError(
                f"Descriptor block {component.name} must have a sample axis."
            )

        if expected_n_samples is None:
            expected_n_samples = X.shape[0]
        elif X.shape[0] != expected_n_samples:
            raise ValueError(
                f"Descriptor block {component.name} has {X.shape[0]} samples, "
                f"but expected {expected_n_samples}."
            )

        prepared_blocks.append(X.reshape(X.shape[0], -1))

    return prepared_blocks
