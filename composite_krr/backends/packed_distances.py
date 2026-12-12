"""Lossless panel storage for symmetric Torch CV training distances."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PackedDistances:
    values: object
    shape: tuple
    panel_size: int

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def device(self):
        return self.values.device

    @property
    def nbytes(self):
        return self.values.nbytes

    def to(self, *, device, dtype):
        return PackedDistances(self.values.to(device=device, dtype=dtype), self.shape, self.panel_size)

    def dense(self):
        return self.unpack(self.values)

    def unpack(self, values):
        """Expand packed values along their last axis, preserving any candidate batch."""
        result = values.new_empty((*values.shape[:-1], *self.shape))
        for start, stop, panel in self.panel_views(values):
            result[..., start:stop, :stop] = panel
            if start:
                result[..., :start, start:stop] = panel[..., :start].transpose(-2, -1)
        return result

    def panel_views(self, values):
        offset = 0
        for start in range(0, self.shape[0], self.panel_size):
            stop = min(start + self.panel_size, self.shape[0])
            length = (stop - start) * stop
            panel = values[..., offset:offset + length].view(*values.shape[:-1], stop - start, stop)
            yield start, stop, panel
            offset += length


def pack_distances(matrix, panel_size=1024):
    """Keep full diagonal tiles and mirror off-diagonal values only after checking equality."""
    if len(matrix) <= panel_size:
        return matrix
    for start in range(panel_size, len(matrix), panel_size):
        stop = min(start + panel_size, len(matrix))
        if not matrix[start:stop, :start].equal(matrix[:start, start:stop].T):
            return matrix
    size = len(matrix)
    count = sum(min(panel_size, size - start) * min(start + panel_size, size)
                for start in range(0, size, panel_size))
    packed = PackedDistances(matrix.new_empty(count), tuple(matrix.shape), panel_size)
    for start, stop, panel in packed.panel_views(packed.values):
        panel.copy_(matrix[start:stop, :stop])
    return packed


def dense_distance(distance):
    return distance.dense() if isinstance(distance, PackedDistances) else distance


def packed_sample(distance, max_values):
    """Read exactly the row-major stride used by dense bandwidth estimation."""
    from composite_krr.backends.torch_runtime import require_torch
    torch = require_torch()
    n, panel = distance.shape[0], distance.panel_size
    step = max(1, (n*n + max_values - 1) // max_values)
    sample = distance.values.new_empty((n*n + step - 1) // step)
    # Bound the temporary int64 lookup tables even for two million samples.
    for offset in range(0, len(sample), 2**18):
        end = min(offset + 2**18, len(sample))
        index = torch.arange(offset, end, device=distance.device).mul_(step)
        row, col = index // n, index % n
        # Mirror off-diagonal panels only. Diagonal tiles are stored in full.
        swap = (col // panel) > (row // panel)
        i, j = torch.where(swap, col, row), torch.where(swap, row, col)
        start = (i // panel) * panel
        width = (start + panel).clamp_max_(n)
        sample[offset:end] = distance.values[start * (start + panel) // 2 + (i - start) * width + j]
    return sample


def direct_packed(X, *, p, squared, block_size, dtype, device, panel_size=512):
    """Build only lower panels, including the diagonal, for exact G4 metrics."""
    from composite_krr.backends.torch_distances import _euclidean_squared
    from composite_krr.backends.torch_runtime import as_torch_tensor, resolve_torch
    torch, dtype, device = resolve_torch(dtype=dtype, device=device)
    x = as_torch_tensor(X, torch=torch, device=device, dtype=dtype)
    n = len(x)
    if p not in (1, 2) or (squared and p != 2):
        raise ValueError("Expected L1 or Euclidean distances")
    length = sum(min(panel_size, n-i) * min(i+panel_size, n) for i in range(0, n, panel_size))
    result = PackedDistances(x.new_empty(length), (n, n), panel_size)
    for start, stop, out in result.panel_views(result.values):
        if p == 1:
            out.copy_(torch.cdist(x[start:stop], x[:stop], p=1))
        else:
            out.copy_(_euclidean_squared(x[start:stop], x[:stop], block_size, torch))
            if not squared:
                out.sqrt_()
        diagonal = out[:, start:]
        diagonal.fill_diagonal_(0.)
        if p == 2:
            # GEMM may round opposite entries differently. The transposed
            # Cholesky view and both adjoint triangles must agree.
            lower = diagonal.tril(-1)
            torch.add(lower, lower.T, out=diagonal)
    return result
