"""Run-scoped exact G4 cache policy and optional CUDA high-water marks."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from composite_krr.backends.torch_runtime import require_torch


@dataclass
class Policy:
    options: frozenset = frozenset()
    profile: bool = False
    phases: list = field(default_factory=list)
    counters: Counter = field(default_factory=Counter)
    phase: str = "setup"
    stream: object = None
    device: object = None
    estimate: dict = field(default_factory=dict)
    budget_bytes: int | None = None

    def mark(self, following):
        if not self.profile:
            return
        torch = require_torch()
        if torch.cuda.is_available() and str(self.device) != 'cpu':
            cuda = torch.cuda
            index = torch.device(self.device or 'cuda').index
            device = cuda.current_device() if index is None else index
            free, total = cuda.mem_get_info(device)
            self.phases.append(dict(phase=self.phase, device=device,
                peak_allocated_bytes=cuda.max_memory_allocated(device),
                peak_reserved_bytes=cuda.max_memory_reserved(device),
                end_allocated_bytes=cuda.memory_allocated(device),
                free_bytes=free, total_bytes=total))
            cuda.reset_peak_memory_stats(device)
        self.phase = following

    def report(self):
        return dict(options=sorted(self.options), phases=self.phases, counters=dict(self.counters),
                    initial_estimate=self.estimate)


_current = ContextVar("cv_memory", default=None)
_transfers: ContextVar[Counter | None] = ContextVar("distance_transfers", default=None)


@contextmanager
def distance_transfers():
    """Count distance payloads across nested cache policies, including FP64 retries."""
    counts = Counter(host_to_device_bytes=0, device_to_host_bytes=0)
    token = _transfers.set(counts)
    try:
        yield counts
    finally:
        _transfers.reset(token)


def record_transfer(matrix, destination):
    counts = _transfers.get()
    if counts is None:
        return
    host = matrix.device.type == "cpu"
    if host != (str(destination) == "cpu"):
        counts["host_to_device_bytes" if host else "device_to_host_bytes"] += matrix.nbytes


@contextmanager
def using(options, profile=False, device=None, *, resident_cache_gib=None):
    budget = None if resident_cache_gib is None else int(resident_cache_gib * 2**30)
    policy = Policy(frozenset(options), profile, device=None if device == 'auto' else device,
                    budget_bytes=budget)
    token = _current.set(policy)
    try:
        yield policy
    finally:
        _current.reset(token)


def enabled(option):
    policy = _current.get()
    return policy is not None and option in policy.options


def mark(phase):
    policy = _current.get()
    if policy is not None:
        policy.mark(phase)


def count(key, value):
    policy = _current.get()
    if policy is not None and policy.profile:
        policy.counters[key] += value


def finish(runtime):
    policy = _current.get()
    if policy is None or not policy.profile:
        return
    policy.mark("done")
    runtime["cv_memory"] = policy.report()
    # Preserve the whole-run high-water marks across interval resets.
    for gpu in runtime["gpus"]:
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            gpu[key] = max([gpu.get(key, 0)] + [p[key] for p in policy.phases if p["device"] == gpu["index"]])


def estimate(folds, components, itemsize, device, logger):
    """Initial resident distances plus a dense solve allowance, before expansion."""
    policy = _current.get()
    if policy is None or policy.estimate or not (policy.profile or enabled("tiled")):
        return
    panel = 512 if enabled("tiled") else 1024
    train = valid = largest = 0
    for x, y in folds:
        n = len(x)
        train += sum(min(panel, n-i) * min(i+panel, n) for i in range(0, n, panel))
        valid += n * len(y)
        largest = max(largest, n*n)
    stored = 4 if enabled("float32_storage") else itemsize
    resident = components * stored * (train + (0 if enabled("stream_validation") else valid))
    workspace = 2 * largest * itemsize
    policy.estimate = dict(resident_bytes=resident, solve_allowance_bytes=workspace,
                           validation_bytes=valid * components * stored)
    if device.type == "cuda":
        free, _ = require_torch().cuda.mem_get_info(device)
        policy.estimate["free_bytes"] = free
        logger.info("Initial GPU estimate | %.2f GiB cache + %.2f GiB solve | %.2f GiB free",
                    resident / 2**30, workspace / 2**30, free / 2**30)
        if resident + workspace > free:
            logger.warning("Estimated initial packed cache plus solve allowance exceeds free GPU memory.")
    logger.debug("Initial packed CV estimate before expansion: %s", policy.estimate)


def set_resident(base, index, resident):
    """Move a base geometry only at screen boundaries, before aliasing its live terms."""
    for fold in base.folds:
        banks = [fold.train_distances]
        if not enabled("stream_validation"):
            banks.append(fold.validation_train_distances)
        for bank in banks:
            d = bank[index]
            device = fold.y_train_transformed.device if resident else require_torch().device("cpu")
            if d.device != device:
                count("restored_bytes" if resident else "evicted_bytes", d.nbytes)
                record_transfer(d, device)
                bank[index] = d.to(device=device, dtype=d.dtype)


def validation_host(data):
    if data.device.type == "cpu":
        return data
    # Synchronous D2H before the producer releases this cache entry.
    record_transfer(data, "cpu")
    return require_torch().empty_like(data, device="cpu", pin_memory=True).copy_(data)


def balance_validation(sources):
    """Place whole validation geometries before creating aliased mixture views."""
    policy = _current.get()
    if policy is None or policy.budget_bytes is None:
        return
    uses = Counter()
    banks = {}
    for cache, index in sources:
        key = (id(cache), index)
        uses[key] += 1
        banks[key] = cache.folds
    train_bytes = sum(f.train_distances[i].nbytes for (_, i), folds in banks.items() for f in folds)
    available = policy.budget_bytes - train_bytes
    # Stable ties favor the incumbent and avoid moving frequently reused matrices.
    moves = []
    for key, _ in uses.most_common():
        _, i = key
        folds = banks[key]
        size = sum(f.validation_train_distances[i].nbytes for f in folds)
        keep = size <= available
        if keep:
            available -= size
        for f in folds:
            device = f.y_train_transformed.device
            matrix = f.validation_train_distances[i]
            if device.type == "cuda" and (matrix.device == device) != keep:
                moves.append((keep, f, i, device))
    for keep, fold, i, device in sorted(moves, key=lambda move: move[0]):
        matrix = fold.validation_train_distances[i]
        count("validation_restored_bytes" if keep else "validation_offloaded_bytes", matrix.nbytes)
        if keep:
            record_transfer(matrix, device)
        fold.validation_train_distances[i] = matrix.to(device) if keep else validation_host(matrix)


def compute_matrix(matrix, device):
    """Stage one validation matrix while retaining the original reduction order."""
    if matrix.device == device:
        return matrix
    count("streamed_bytes", matrix.nbytes)
    record_transfer(matrix, device)
    return matrix.to(device, non_blocking=True)


def slabs(matrix, device, elements=2**22):
    """Yield contiguous row slabs. Two bounded slots overlap pinned H2D with computation."""
    torch = require_torch()
    rows = max(1, elements // max(1, matrix.shape[1]))
    if matrix.device == device:
        for start in range(0, len(matrix), rows):
            yield start, matrix[start:start+rows]
        return
    policy = _current.get()
    compute = torch.cuda.current_stream(device)
    if policy.stream is None:
        policy.stream = torch.cuda.Stream(device=device)
    copy = policy.stream
    slots = [torch.empty_like(matrix[:rows], device=device) for _ in range(2)]
    copy.wait_stream(compute)
    consumed = [None, None]
    try:
        for i, start in enumerate(range(0, len(matrix), rows)):
            k = i % 2
            src = matrix[start:start+rows]
            tile = slots[k][:len(src)]
            with torch.cuda.stream(copy):
                if consumed[k] is not None:
                    copy.wait_event(consumed[k])
                tile.copy_(src, non_blocking=True)
                ready = copy.record_event()
            compute.wait_event(ready)
            count("streamed_bytes", src.nbytes)
            record_transfer(src, device)
            yield start, tile
            consumed[k] = compute.record_event()
    finally:
        compute.wait_stream(copy)
