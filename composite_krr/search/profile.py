"""Optional phase timings for single-device exact gradient searches."""
from collections import Counter
from contextlib import contextmanager
from time import perf_counter


class SearchProfile:
    """Time CPU work or CUDA stream intervals without a barrier per phase."""

    def __init__(self, device):
        self.seconds = Counter()
        self.calls = Counter()
        self.terms = Counter()
        self.pending = []
        self.stream = None
        if device.type == 'cuda':
            from composite_krr.backends.torch_runtime import require_torch
            self.cuda = require_torch().cuda
            self.stream = self.cuda.current_stream(device)

    @contextmanager
    def phase(self, name):
        self.calls[name] += 1
        if self.stream is None:
            start = perf_counter()
            try:
                yield
            finally:
                self.seconds[name] += perf_counter() - start
        else:
            start = self.cuda.Event(enable_timing=True)
            end = self.cuda.Event(enable_timing=True)
            start.record(self.stream)
            try:
                yield
            finally:
                end.record(self.stream)
                self.pending.append((name, start, end))

    def collect(self):
        # Called after the existing device-to-host result copy or final sync.
        for name, start, end in self.pending:
            self.seconds[name] += start.elapsed_time(end) / 1000
        self.pending.clear()

    def summary(self):
        self.collect()
        return dict(timer='cuda_events' if self.stream is not None else 'perf_counter',
                    seconds=dict(self.seconds), calls=dict(self.calls), terms=dict(self.terms))
