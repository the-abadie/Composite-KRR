"""Lossless panel storage for symmetric Torch CV training distances."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PackedDistances:
    panels: tuple
    shape: tuple

    @property
    def dtype(self):
        return self.panels[0].dtype

    @property
    def device(self):
        return self.panels[0].device

    @property
    def nbytes(self):
        return sum(panel.nbytes for panel in self.panels)

    def to(self, *, device, dtype):
        return PackedDistances(tuple(p.to(device=device, dtype=dtype) for p in self.panels), self.shape)

    def dense(self):
        result = self.panels[0].new_empty(self.shape)
        start = 0
        for panel in self.panels:
            stop = start + panel.shape[0]
            result[start:stop, :stop] = panel
            result[:start, start:stop] = panel[:, :start].T
            start = stop
        return result


def pack_distances(matrix, panel_size=1024):
    """Keep full diagonal tiles and mirror off-diagonal values only after checking equality."""
    if len(matrix) <= panel_size:
        return matrix
    for start in range(panel_size, len(matrix), panel_size):
        stop = min(start + panel_size, len(matrix))
        if not matrix[start:stop, :start].equal(matrix[:start, start:stop].T):
            return matrix
    from composite_krr.torch_runtime import require_torch
    torch = require_torch()
    panels = tuple(matrix[start:start + panel_size, :start + panel_size].clone(memory_format=torch.contiguous_format)
                   for start in range(0, len(matrix), panel_size))
    return PackedDistances(panels, tuple(matrix.shape))


def dense_distance(distance):
    return distance.dense() if isinstance(distance, PackedDistances) else distance
