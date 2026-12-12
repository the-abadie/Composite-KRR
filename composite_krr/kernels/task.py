"""Separable output kernel for fully observed multi-target KRR."""
import numpy as np


def fit_task_kernel(y, strength):
    """Shrink the training-target correlation towards the identity.

    None selects the ordinary scalar-kernel solve. A constant target has
    unit diagonal and zero covariance with every other target.
    """
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("task_coupling must be finite and in [0, 1].")
    if strength == 0 or y.ndim == 1 or y.shape[1] == 1:
        return None
    if hasattr(y, "detach"):
        y = y.detach().cpu().numpy()
    centered = np.asarray(y, dtype=np.float64) - y[0]
    centered -= centered.mean(axis=0)
    lengths = np.linalg.norm(centered, axis=0)
    centered /= np.where(lengths > 0, lengths, 1)
    kernel = strength * (centered.T @ centered)
    np.fill_diagonal(kernel, 1.)
    return kernel


def solve_task_kernel(gram, rhs, alpha, task_kernel):
    """Solve G W B + alpha W = rhs B without building a Kronecker matrix.

    Exact KRR uses G=K and rhs=Y. Nyström uses the feature Gram and
    feature/target cross-product. The returned coefficients include B, so
    prediction uses the ordinary input-kernel or feature multiplication.
    """
    output_values, output_vectors = np.linalg.eigh(task_kernel)
    # Remove round-off in null task directions at full coupling.
    tol = np.finfo(float).eps * len(output_values) * output_values[-1]
    output_values = np.where(output_values > tol, output_values, 0.)
    if isinstance(gram, np.ndarray):
        input_values, input_vectors = np.linalg.eigh(gram)
        output_vectors = output_vectors.astype(gram.dtype, copy=False)
        output_values = output_values.astype(gram.dtype, copy=False)
    else:
        from composite_krr.backends.torch_runtime import require_torch
        torch = require_torch()
        input_values, input_vectors = torch.linalg.eigh(gram)
        output_vectors = torch.as_tensor(output_vectors, dtype=gram.dtype, device=gram.device)
        output_values = torch.as_tensor(output_values, dtype=gram.dtype, device=gram.device)
    denominator = input_values[..., None] * output_values + alpha
    if (denominator <= 0).any():
        message = "Coupled ridge system is not positive definite."
        if isinstance(gram, np.ndarray):
            raise np.linalg.LinAlgError(message)
        raise torch.linalg.LinAlgError(f"linalg.eigh: {message}")
    projected = (input_vectors.swapaxes(-1, -2) @ rhs) @ output_vectors
    return (input_vectors @ (projected * (output_values / denominator))) @ output_vectors.T
