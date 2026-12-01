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
