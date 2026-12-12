"""PyTorch pairwise distances shared by exact and Nyström workloads."""
from composite_krr.backends.torch_runtime import (
    as_torch_tensor,
    require_torch,
    resolve_torch_device,
    resolve_torch_dtype,
)


def _euclidean_squared(X, Y, block_size, torch):
    """Reuse the Gram allocation and preserve (xx + yy) - 2*xy rounding."""
    xx = torch.sum(X * X, dim=1)
    yy = xx if Y is X else torch.sum(Y * Y, dim=1)
    gram = X @ Y.T
    if gram.requires_grad:
        return torch.clamp(xx[:, None] + yy[None, :] - 2.0 * gram, min=0.0)
    gram.mul_(-2.0)
    # A small positive self-distance is amplified by fractional powers.
    # Re-evaluate cancellation-prone pairs directly, with bounded scratch
    # even for descriptors containing many repeated rows.
    tol = 8 * torch.finfo(X.dtype).eps * X.shape[1]
    slab = max(1, min(block_size, 2**21 // max(1, len(Y))))
    batch = max(1, 2**20 // max(1, X.shape[1]))
    for start in range(0, len(X), slab):
        stop = start + slab
        tile = gram[start:stop]
        norms = xx[start:stop, None] + yy[None, :]
        tile.add_(norms)
        near = (tile <= norms.mul_(tol)) & (norms > 0)
        if X is Y:
            near[:, start:stop].fill_diagonal_(False)
        rows, cols = near.nonzero(as_tuple=True)
        for offset in range(0, len(rows), batch):
            i = rows[offset:offset+batch]
            j = cols[offset:offset+batch]
            diff = X[start:stop].index_select(0, i) - Y.index_select(0, j)
            tile[i, j] = diff.square_().sum(1)
    if X is Y:
        gram.fill_diagonal_(0)
    return gram.clamp_min_(0.0)


def pairwise_self_lp_distance_pytorch(
    X,
    p: float,
    block_size: int = 1024,
    squared: bool = False,
    dtype=None,
    device: str | None = "auto",
):
    torch = require_torch()
    resolved_device = resolve_torch_device(torch, device)
    resolved_dtype = resolve_torch_dtype(torch, dtype)
    X = as_torch_tensor(X, torch=torch, device=resolved_device, dtype=resolved_dtype)

    if X.ndim != 2:
        raise ValueError(f"X must be a 2D tensor of shape (N, D), got {tuple(X.shape)}.")
    if p < 1:
        raise ValueError("p must be >= 1")
    if squared and p != 2:
        raise ValueError("`squared=True` only valid for p=2.")

    n_samples = X.shape[0]
    if n_samples == 0:
        return torch.empty((0, 0), dtype=resolved_dtype, device=resolved_device)
    if n_samples == 1:
        return torch.zeros((1, 1), dtype=resolved_dtype, device=resolved_device)

    if p == 2:
        dist2 = _euclidean_squared(X, X, block_size, torch)
        if squared:
            return dist2
        dist = torch.sqrt(dist2) if dist2.requires_grad else dist2.sqrt_()
        dist.fill_diagonal_(0.0)
        return dist

    if p == 1:
        # Each slab covers the lower triangle and its diagonal tile. Mirroring
        # the rest avoids computing both orientations of wide L1 distances.
        slab_size = min(256, block_size)
        if X.is_cuda and 0 < slab_size < n_samples and not X.requires_grad:
            dist = torch.empty((n_samples, n_samples), dtype=X.dtype, device=X.device)
            for start in range(0, n_samples, slab_size):
                stop = min(start + slab_size, n_samples)
                slab = torch.cdist(X[start:stop], X[:stop], p=1)
                dist[start:stop, :stop] = slab
                dist[:start, start:stop] = slab[:, :start].T
        else:
            dist = torch.cdist(X, X, p=1)
        dist.fill_diagonal_(0.0)
        return dist

    dist = torch.empty(
        (n_samples, n_samples),
        dtype=resolved_dtype,
        device=resolved_device,
    )
    for i0 in range(0, n_samples, block_size):
        i1 = min(i0 + block_size, n_samples)
        xi = X[i0:i1]
        for j0 in range(i0, n_samples, block_size):
            j1 = min(j0 + block_size, n_samples)
            xj = X[j0:j1]
            block = torch.sum(torch.abs(xi[:, None, :] - xj[None, :, :]) ** p, dim=2)
            block = block ** (1.0 / p)
            dist[i0:i1, j0:j1] = block
            if j0 != i0:
                dist[j0:j1, i0:i1] = block.T
    dist.fill_diagonal_(0.0)
    return dist


def pairwise_cross_lp_distance_pytorch(
    X,
    Y,
    p: float,
    block_size: int = 1024,
    squared: bool = False,
    dtype=None,
    device: str | None = "auto",
):
    torch = require_torch()
    resolved_device = resolve_torch_device(torch, device)
    resolved_dtype = resolve_torch_dtype(torch, dtype)
    X = as_torch_tensor(X, torch=torch, device=resolved_device, dtype=resolved_dtype)
    Y = as_torch_tensor(Y, torch=torch, device=resolved_device, dtype=resolved_dtype)

    if X.ndim != 2:
        raise ValueError(f"X must be a 2D tensor of shape (N, D), got {tuple(X.shape)}.")
    if Y.ndim != 2:
        raise ValueError(f"Y must be a 2D tensor of shape (M, D), got {tuple(Y.shape)}.")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"X and Y must have the same feature dimension, got {X.shape[1]} "
            f"and {Y.shape[1]}."
        )
    if p < 1:
        raise ValueError("p must be >= 1")
    if squared and p != 2:
        raise ValueError("`squared=True` only valid for p=2.")

    n_left = X.shape[0]
    n_right = Y.shape[0]
    if n_left == 0 or n_right == 0:
        return torch.empty(
            (n_left, n_right),
            dtype=resolved_dtype,
            device=resolved_device,
        )

    if p == 2:
        dist2 = _euclidean_squared(X, Y, block_size, torch)
        if squared:
            return dist2
        return torch.sqrt(dist2) if dist2.requires_grad else dist2.sqrt_()

    if p == 1:
        return torch.cdist(X, Y, p=1)

    dist = torch.empty(
        (n_left, n_right),
        dtype=resolved_dtype,
        device=resolved_device,
    )
    for i0 in range(0, n_left, block_size):
        i1 = min(i0 + block_size, n_left)
        xi = X[i0:i1]
        for j0 in range(0, n_right, block_size):
            j1 = min(j0 + block_size, n_right)
            yj = Y[j0:j1]
            block = torch.sum(torch.abs(xi[:, None, :] - yj[None, :, :]) ** p, dim=2)
            dist[i0:i1, j0:j1] = block ** (1.0 / p)
    return dist
