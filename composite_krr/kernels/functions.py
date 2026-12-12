from dataclasses import dataclass

from composite_krr.kernels.metrics import decode
import numpy as np
from scipy.spatial.distance import pdist, squareform, cdist

from composite_krr.backends.torch_distances import (
    pairwise_cross_lp_distance_pytorch as pairwise_cross_lp_distance_pytorch,
    pairwise_self_lp_distance_pytorch as pairwise_self_lp_distance_pytorch,
)


@dataclass(frozen=True)
class KernelDistanceSpec:
    kernel_type: str
    p: float
    squared: bool


class UnsupportedDistanceKernelError(ValueError):
    pass


def distance_spec_for_kernel(kernel_type: str) -> KernelDistanceSpec:
    if not isinstance(kernel_type, str):
        raise UnsupportedDistanceKernelError(
            f"Kernel type must be a string, got {type(kernel_type).__name__}."
        )

    kernel_type = kernel_type.lower()
    if ":" in kernel_type or kernel_type == "exponential":
        metric, _, _ = decode(kernel_type)
        l1 = metric == "l1" or metric.startswith("w1_")
        return KernelDistanceSpec(kernel_type, 1 if l1 else 2, not l1)
    if kernel_type in ("rbf", "matern32", "matern52", "rational_quadratic"):
        return KernelDistanceSpec(kernel_type=kernel_type, p=2, squared=True)
    if kernel_type == "laplacian":
        return KernelDistanceSpec(kernel_type=kernel_type, p=1, squared=False)
    raise UnsupportedDistanceKernelError(
        f'Kernel "{kernel_type}" is not supported by the distance cache.'
    )


def pairwise_self_lp_distance(
    X: np.ndarray,
    p:float,
    block_size:int = 1024,
    squared:bool = False,
    dtype:np.dtype | type = np.float64,
    use_scipy_for_p1_p2:bool = True
) -> np.ndarray:
    """
    Compute pairwise Lp distances between rows of X.
    Parameters
    ----------
    X:
        Array of shape (N, D).
    p:
        Lp norm order. Must satisfy p >= 1.
    block_size:
        Number of rows per block for the general p implementation.
        Larger is faster but uses more memory.
    dtype:
        Floating dtype used internally.
    use_scipy_for_p1_p2:
        If True, use scipy.spatial.distance.pdist for p=1 and p=2.
    Returns
    -------
    dist:
        Symmetric array of shape (N, N), where dist[i, j] = ||X[i] - X[j]||_p.
    """
    X = np.asarray(X, dtype=dtype)

    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array of shape (N, D), got shape {X.shape}")
    if p < 1:
        raise ValueError("p must be >= 1")

    if squared and p != 2:
        raise ValueError("`squared = True` only valid for p=2 (rbf).")

    N, D = X.shape

    if N == 0:
        return np.empty((0, 0), dtype=dtype)
    if N == 1:
        return np.zeros((1, 1), dtype=dtype)

    # Fast scipy paths for common norms.
    if use_scipy_for_p1_p2 and p in (1, 2):
        if p == 1:
            metric = "cityblock"
        else:
            metric = "sqeuclidean" if squared else "euclidean"
        return squareform(pdist(X, metric=metric)).astype(dtype, copy=False)

    # Fast NumPy-only Euclidean distance path.
    # Uses ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x@y.
    if p == 2:
        sq_norms = np.einsum("ij,ij->i", X, X)
        dist2 = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (X @ X.T)
        # Small negative values can appear from floating point roundoff.
        np.maximum(dist2, 0.0, out=dist2)
        if squared:
            return dist2
        dist = np.sqrt(dist2, out=dist2)
        np.fill_diagonal(dist, 0.0)
        return dist

    # General blockwise implementation for arbitrary p.
    # Avoids materializing X[:, None, :] - X[None, :, :], which is (N, N, D).
    dist = np.empty((N, N), dtype=dtype)
    for i0 in range(0, N, block_size):
        i1 = min(i0 + block_size, N)
        Xi = X[i0:i1]

        for j0 in range(i0, N, block_size):
            j1 = min(j0 + block_size, N)
            Xj = X[j0:j1]

            # Shape: (i_block, j_block, D)
            diff = np.abs(Xi[:, None, :] - Xj[None, :, :])

            # Lp distance: sum(abs(diff)^p)^(1/p)
            block = np.sum(diff**p, axis=2) ** (1.0 / p)
            dist[i0:i1, j0:j1] = block

            if j0 != i0:
                dist[j0:j1, i0:i1] = block.T

    np.fill_diagonal(dist, 0.0)
    return dist


def pairwise_cross_lp_distance(
    X: np.ndarray,
    Y: np.ndarray,
    p: float,
    block_size: int = 1024,
    squared: bool = False,
    dtype: np.dtype | type = np.float64,
    use_scipy_for_p1_p2: bool = True,
) -> np.ndarray:
    """
    Compute pairwise Lp distances between rows of X and rows of Y.

    Returns
    -------
    dist:
        Array of shape (X.shape[0], Y.shape[0]), where
        dist[i, j] = ||X[i] - Y[j]||_p.
    """
    X = np.asarray(X, dtype=dtype)
    Y = np.asarray(Y, dtype=dtype)

    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array of shape (N, D), got {X.shape}")
    if Y.ndim != 2:
        raise ValueError(f"Y must be a 2D array of shape (M, D), got {Y.shape}")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"X and Y must have the same feature dimension, got "
            f"{X.shape[1]} and {Y.shape[1]}."
        )
    if p < 1:
        raise ValueError("p must be >= 1")
    if squared and p != 2:
        raise ValueError("`squared=True` only valid for p=2.")

    N, D = X.shape
    M = Y.shape[0]

    if N == 0 or M == 0:
        return np.empty((N, M), dtype=dtype)

    if use_scipy_for_p1_p2 and p in (1, 2):
        if p == 1:
            return cdist(X, Y, metric="cityblock").astype(dtype, copy=False)
        metric = "sqeuclidean" if squared else "euclidean"
        return cdist(X, Y, metric=metric).astype(dtype, copy=False)

    if p == 2:
        x_sq_norms = np.einsum("ij,ij->i", X, X)
        y_sq_norms = np.einsum("ij,ij->i", Y, Y)
        dist2 = x_sq_norms[:, None] + y_sq_norms[None, :] - 2.0 * (X @ Y.T)
        np.maximum(dist2, 0.0, out=dist2)
        if squared:
            return dist2
        return np.sqrt(dist2, out=dist2)

    dist = np.empty((N, M), dtype=dtype)
    for i0 in range(0, N, block_size):
        i1 = min(i0 + block_size, N)
        Xi = X[i0:i1]

        for j0 in range(0, M, block_size):
            j1 = min(j0 + block_size, M)
            Yj = Y[j0:j1]

            diff = np.abs(Xi[:, None, :] - Yj[None, :, :])
            dist[i0:i1, j0:j1] = np.sum(diff**p, axis=2) ** (1.0 / p)

    return dist


def radial_numpy(distance, gamma, family, *, out=None):
    """Transform a cached distance without mutating it unless out aliases it."""
    _, family, power = decode(distance_spec_for_kernel(family).kernel_type)
    if family in ("power", "exponential"):
        z = np.power(distance, .5 if power is None else power/2, out=out)
        z *= -float(gamma)
        return np.exp(z, out=z)
    if family == "rbf":
        z = np.multiply(distance, -float(gamma), out=out)
        return np.exp(z, out=z)
    z = np.multiply(distance, float(gamma), out=out)
    if family == "rational_quadratic":
        z += 1
        return np.reciprocal(z, out=z)
    # gamma = 1/(2 length_scale**2). Beyond t=800 even float64
    # rounds the kernel to zero. Limit before forming the polynomial.
    np.minimum(z, 640000, out=z)
    z *= 6 if family == "matern32" else 10
    np.sqrt(z, out=z)
    factor = 1 + z
    if family == "matern52":
        factor += z * z / 3
    np.exp(np.negative(z, out=z), out=z)
    return np.multiply(z, factor, out=z)


def radial_torch(distance, gamma, family, *, out=None):
    """Vectorized device operations for scalar and batched bandwidths."""
    _, family, power = decode(distance_spec_for_kernel(family).kernel_type)
    if family in ("power", "exponential"):
        from composite_krr.backends.torch_runtime import require_torch
        torch = require_torch()
        if getattr(gamma, "ndim", 0):
            distance = distance.expand(torch.broadcast_shapes(distance.shape, gamma.shape))
        z = torch.pow(distance, .5 if power is None else power/2, out=out)
        return z.mul_(-gamma).exp_()
    exponential = family == "rbf"
    scale = -gamma if exponential else gamma
    if out is None:
        z = distance * scale
    else:
        from composite_krr.backends.torch_runtime import require_torch
        z = require_torch().mul(distance, scale, out=out)
    if exponential:
        return z.exp_()
    if family == "rational_quadratic":
        return z.add_(1).reciprocal_()

    # Bound polynomial scratch space to 64 MiB for contiguous float64 batches.
    # Splitting views does not copy the distance cache or synchronize CUDA.
    scale = 6 if family == "matern32" else 10
    if z.requires_grad:
        t = (z.clamp_max(640000) * scale).sqrt()
        factor = 1 + t if family == "matern32" else 1 + t + t.square() / 3
        return factor * (-t).exp()
    z.clamp_max_(640000).mul_(scale).sqrt_()
    chunks = z.view(-1).split(2**23) if z.is_contiguous() and z.numel() > 2**23 else (z,)
    for t in chunks:
        factor = t + 1
        if family == "matern52":
            factor.addcmul_(t, t, value=1 / 3)
        t.neg_().exp_().mul_(factor)
        del factor
    return z


def pairwise_kernel(X, Y=None, *, metric, gamma):
    """Direct NumPy fit, prediction and alignment share the same kernel map."""
    if ":" in metric or metric == "exponential":
        spec = distance_spec_for_kernel(metric)
        other = X if Y is None else Y
        distance = cdist(X, other, "sqeuclidean" if spec.squared else "cityblock")
        return radial_numpy(distance, gamma, metric, out=distance)
    if metric.lower() in ("matern32", "matern52", "rational_quadratic"):
        distance = (pairwise_self_lp_distance(X, 2, squared=True, dtype=X.dtype)
                    if Y is None or Y is X else
                    pairwise_cross_lp_distance(X, Y, 2, squared=True, dtype=X.dtype))
        return radial_numpy(distance, gamma, metric, out=distance)
    from sklearn.metrics.pairwise import pairwise_kernels
    return pairwise_kernels(X, Y, metric=metric, gamma=gamma, filter_params=True, n_jobs=1)
