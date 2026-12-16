"""Bounded host staging for alternate G4 screening geometries."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from time import perf_counter

from composite_krr.cv.memory import enabled, record_transfer
from composite_krr.kernels.bandwidth import _positive_finite_median
from composite_krr.kernels.metrics import metric_of


@dataclass(frozen=True)
class Staged:
    # Store only distances in frozen split order. A one-fold builder can
    # number every fold zero, and its targets do not belong to the incumbent.
    matrices: tuple
    medians: tuple

    @property
    def nbytes(self):
        return sum(matrix.nbytes for pair in self.matrices for matrix in pair)


class ScreeningDistances:
    """One optimizer invocation, bound to its own immutable alternate builder.

    That builder fixes the split order, source mapping, fitted preprocessing
    recipe and precision. Only block and metric vary within this namespace.
    Never use this store in a precision retry, final rescore or refit.
    """

    def __init__(self, build, limit=0, *, across_cycles=False):
        self.build = build
        self.limit = limit
        self.across_cycles = across_cycles
        self.entries = OrderedDict()
        self.retained = 0
        self.seen = set()
        self.start_screen()

    def start_screen(self, trace=None):
        self.trace = trace
        self.started = perf_counter()
        self.stats = dict(limit_bytes=self.limit, peak_bytes=self.retained,
                          builds=0, rebuilds=0, fold_builds=0, admission_hits=0,
                          screen_hits=0, evictions=0, oversized=0, d2h_bytes=0, h2d_bytes=0)

    def clear(self):
        self.entries.clear()
        self.retained = 0

    def finish_screen(self):
        if not self.across_cycles:
            self.clear()
        return dict(self.stats, retained_bytes=self.retained, seconds=perf_counter() - self.started)

    def _record_build(self, key, folds):
        self.stats["builds"] += 1
        self.stats["fold_builds"] += folds
        self.stats["rebuilds"] += int(key in self.seen)
        self.seen.add(key)

    def _retain(self, key, entry):
        if not self.limit:
            return
        size = entry.nbytes
        if size > self.limit:
            self.stats["oversized"] += 1
            return
        while self.retained + size > self.limit:
            self.retained -= self.entries.popitem(last=False)[1].nbytes
            self.stats["evictions"] += 1
        self.entries[key] = entry
        self.retained += size
        self.stats["peak_bytes"] = max(self.stats["peak_bytes"], self.retained)

    def stage(self, index, family, n_folds):
        key = index, metric_of(family)
        if key in self.entries:
            self.stats["screen_hits"] += 1
            if self.trace:
                self.trace.hits["staged"] += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        self._record_build(key, n_folds)
        matrices, medians = [], []
        build = self.trace.builder(self.build, "stage") if self.trace else self.build
        for j in range(n_folds):
            fold, = build(index, family, fold_index=j).folds
            train, = fold.train_distances
            valid, = fold.validation_train_distances
            saved = fold.prior_medians
            medians.append(saved[0] if saved and saved[0] is not None
                           else _positive_finite_median(train, device=train.device))
            self.stats["d2h_bytes"] += sum(d.nbytes for d in (train, valid) if d.device.type != "cpu")
            record_transfer(train, "cpu")
            record_transfer(valid, "cpu")
            matrices.append((train.to(device="cpu", dtype=train.dtype), valid.cpu()))
            del fold, train, valid
        entry = Staged(tuple(matrices), tuple(medians))
        self._retain(key, entry)
        return entry

    def promote(self, base, index, family, purpose="admit"):
        """Give the active set independent lists so rebalancing cannot edit the host store."""
        key = index, metric_of(family)
        entry = self.entries.get(key)
        if entry is None:
            self._record_build(key, len(base.folds))
            build = self.trace.builder(self.build, purpose) if self.trace else self.build
            return build(index, family)
        if self.trace:
            self.trace.hits["promotion"] += 1
        self.stats["admission_hits"] += 1
        self.entries.move_to_end(key)
        folds = []
        for fold, (train, valid) in zip(base.folds, entry.matrices, strict=True):
            device = fold.y_train_transformed.device
            if train.device != device:
                self.stats["h2d_bytes"] += train.nbytes
                record_transfer(train, device)
                train = train.to(device=device, dtype=train.dtype)
            if valid.device != device and not enabled("stream_validation"):
                self.stats["h2d_bytes"] += valid.nbytes
                record_transfer(valid, device)
                valid = valid.to(device=device, dtype=valid.dtype)
            folds.append(replace(fold, train_distances=[train], validation_train_distances=[valid]))
        return replace(base, folds=folds, names=[base.names[index]], kernel_types=[family])
