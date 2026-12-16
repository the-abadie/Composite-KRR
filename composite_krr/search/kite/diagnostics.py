"""Optional G4 screen accounting. Never retain a tensor or evaluate a candidate."""
from collections import Counter
from contextlib import contextmanager
from time import perf_counter

from composite_krr.cv.memory import distance_transfers
from composite_krr.kernels.metrics import metric_of
from composite_krr.search.kite.convergence import GAIN_TOL, PG_TOL, SLOPE_TOL


def residency(base, extras, staging=None):
    """Measure stored distance payloads once per geometry, before mixture aliasing."""
    sizes = Counter(host_bytes=0, device_bytes=0)
    for cache in (base, *extras.values()):
        for fold in cache.folds:
            for bank in (fold.train_distances, fold.validation_train_distances):
                for d in bank:
                    sizes["host_bytes" if d.device.type == "cpu" else "device_bytes"] += d.nbytes
    if staging is not None:
        # CPU promotion may alias live storage. Keep retention separate.
        sizes["staged_host_bytes"] = staging.retained
    return dict(sizes, base_geometries=base.n_components, extra_geometries=len(extras))


class ScreenTrace:
    def __init__(self, source_blocks):
        self.source_blocks = source_blocks
        self.builds = Counter()
        self.hits = Counter(base=0, extra=0)
        self.cost = {}

    def builder(self, build, purpose):
        def measured(index, family, **kwargs):
            cache = build(index, family, **kwargs)
            key = self.source_blocks[index], metric_of(family), purpose
            self.builds[key] += len(cache.folds)
            return cache
        return measured

    @contextmanager
    def measure(self, search, base, extras, staging=None):
        # Search.score can rebuild an incumbent in a nested full-precision policy.
        build = search.build
        before = residency(base, extras, staging)
        sync = search.clock.sync
        sync()
        started = perf_counter()
        with distance_transfers() as transfers:
            search.build = self.builder(build, "retry")
            try:
                yield
            finally:
                search.build = build
        sync()
        seconds = perf_counter() - started
        self.cost = dict(seconds=seconds, **transfers, before=before, after=residency(base, extras, staging),
                         cache_hits=dict(self.hits), fold_builds=sum(self.builds.values()),
                         builds=[dict(block=i, metric=metric, purpose=purpose, folds=n)
                                 for (i, metric, purpose), n in self.builds.items()])


def check_details(pg, slope, gains):
    """Report missing directions explicitly, independently of the two-gain test."""
    projected_ok = pg <= PG_TOL
    slope_ok = None if slope is None else slope >= -SLOPE_TOL
    if not projected_ok or slope_ok is False:
        stationarity = "failed"
    elif slope_ok is None:
        stationarity = "incomplete"
    else:
        stationarity = "passed"
    return dict(projected_ok=projected_ok, slope_ok=slope_ok, stationarity=stationarity,
                gains_ok=len(gains) >= 2 and max(gains[-2:]) < GAIN_TOL)


def stopping_summary(search, reason, check):
    # Strict improvements and the FP64 restart both advance the winning trial ID.
    # A solver's returned iterate need not have won the exact CV comparison.
    winner = search.journal.best_trial
    current = check is not None and check["trial"] == winner
    return dict(reason=reason, trial=winner, last_check=check, checked=current,
                stationarity=check["stationarity"] if current else "unchecked",
                last_slsqp=search.last_slsqp)
