"""Active-set family mixtures for exact KRR. Only fold vectors survive a screen solve."""
from dataclasses import replace
from math import fsum

from metric_search import decode, families_for, metric_of, powers
import numpy as np

from composite_krr.bandwidth import (
    _gamma_center_from_distance_medians, _gamma_centers_from_distance_cache, _positive_finite_median,
)
from composite_krr.cv_memory import enabled, set_resident

FAMILIES = ("rbf", "laplacian", "matern32", "matern52", "rational_quadratic")
MAX_TERMS = 16
MAX_EXTRA_METRICS = 3
PRUNE_WEIGHT = 1e-12


def prune_mixture(params, prefix):
    """Compact a simplex incumbent without changing the original CV trial."""
    keys = [prefix + name for name in ("kernel_blocks", "kernel_types", "gammas", "kernel_weights")]
    entries = list(zip(*(params[k] for k in keys), strict=True))
    live = [term for term in entries if term[-1] >= PRUNE_WEIGHT]
    if not live or not all(np.isfinite(w) and w >= 0 for *_, w in entries):
        raise ValueError("Expected a finite nonnegative mixture with at least one surviving term.")
    if len(live) == len(entries):
        return params
    result = params.copy()
    for key, values in zip(keys, zip(*live), strict=True):
        result[key] = list(values)
    mass = fsum(result[keys[-1]])
    result[keys[-1]] = [w / mass for w in result[keys[-1]]]
    return result


def other_metric(base, block, family):
    return metric_of(family) != metric_of(base.kernel_types[block])


def view(base, extras, terms):
    """Alias packed fold distances by descriptor and metric, including repeated terms."""
    sources = [(extras[i, metric_of(family)], 0) if other_metric(base, i, family) else (base, i)
               for i, family in terms]
    folds = []
    for j, fold in enumerate(base.folds):
        folds.append(replace(fold,
            train_distances=[src.folds[j].train_distances[k] for src, k in sources],
            validation_train_distances=[src.folds[j].validation_train_distances[k] for src, k in sources]))
    return replace(base, folds=folds, names=[base.names[i] for i, _ in terms],
                   kernel_types=[family for _, family in terms])


def slopes(source, index, candidates, vectors, baseline):
    """Derivative along (1-t)K + t K_new, at fixed alpha, averaged across folds."""
    from g1 import _contract
    families, gammas = zip(*candidates)
    count = len(candidates)
    total = 0.
    for fold, (c, g, v) in zip(source.folds, vectors, strict=True):
        def dot(dist, left, validation=False):
            # For host-staged candidates only the current matrix enters VRAM.
            data = dist[index]
            if not (validation and enabled("stream_validation")):
                data = data.to(device=c.device, dtype=c.dtype)
            return _contract([data] * count, left, c, gammas, [0.] * count,
                             families, weights_only=True)
        total = total + (dot(fold.validation_train_distances, g, True) - dot(fold.train_distances, v))
    result = (total / len(vectors)).cpu().numpy() - baseline
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite G3 directional derivative.")
    return result


def _candidates(families, gamma, bounds):
    return [(f, float(np.clip(np.sqrt(gamma), *bounds)) if decode(f)[1] == "exponential"
             else gamma) for f in families]


def _groups(strategy, base, i, channels):
    if strategy in ("m4a", "m4c"):
        yield "l1", ["laplacian"]
        for metric in ("l2", "mahalanobis"):
            prefix = "" if metric == "l2" else metric + ":"
            yield metric, [prefix + f for f in ("power:2.0", "matern32", "matern52", "rational_quadratic")]
        if strategy == "m4c":
            yield "cosine", list(families_for("cosine"))
            if i in channels:
                metric = f"w1_{channels[i]}"
                yield metric, list(families_for(metric))
        return
    if strategy not in ("m2", "m3"):
        # Preserve the historical family ordering and sharing of bandwidths.
        for alternate in (False, True):
            names = [f for f in FAMILIES if other_metric(base, i, f) == alternate]
            if strategy == "m1":
                names = ["power:2.0" if f == "rbf" else f for f in names]
            yield metric_of(names[0]), names
        return
    metrics = ["l1", "l2"]
    if strategy == "m3":
        metrics.extend(["cosine", "mahalanobis"])
        if i in channels:
            metrics.append(f"w1_{channels[i]}")
    for metric in metrics:
        yield metric, list(families_for(metric))


def _stream_alternate(base, build, i, families, bounds, vectors, baseline):
    """Stage a single candidate in RAM until all fold medians determine gamma."""
    medians, staged = [], []
    for j in range(len(vectors)):
        source = build(i, families[0], fold_index=j)
        fold, = source.folds
        train, = fold.train_distances
        valid, = fold.validation_train_distances
        medians.append(_positive_finite_median(train, device=train.device))
        staged.append(replace(fold, train_distances=[train.to(device="cpu", dtype=train.dtype)],
                              validation_train_distances=[valid.cpu()]))
        del source, fold, train, valid
    gamma = _gamma_center_from_distance_medians(medians, bounds)

    candidates = _candidates(families, gamma, bounds)
    return gamma, slopes(replace(base, folds=staged), 0, candidates, vectors, baseline)


def expand(base, extras, params, prefix, legal, build, expired, journal, cycle, epsilons, *,
           diagnostics=None, profile=None, strategy=None, channels=None):
    """Prune zeroes, rank inactive families with one shared adjoint per fold and admit up to four."""
    from g1 import evaluate
    original = params[prefix+"kernel_weights"]
    params = prune_mixture(params, prefix)
    live = list(zip(params[prefix+"kernel_blocks"], params[prefix+"kernel_types"],
                    params[prefix+"gammas"], params[prefix+"kernel_weights"], strict=True))
    pruned = len(original) - len(live)
    active = {(i, f) for i, f, _, _ in live}
    needed = {(i, metric_of(f)) for i, f in active if other_metric(base, i, f)}
    for i in list(extras):
        if i not in needed:
            del extras[i]

    if enabled("active_set"):
        live_base = {i for i, f in active if not other_metric(base, i, f)}
        for i in range(base.n_components):
            if i not in live_base:
                set_resident(base, i, False)

    def point():
        return np.r_[np.log(params[prefix+"alpha"]), np.log([r[2] for r in live]),
                     powers([r[1] for r in live]), [r[3] for r in live]]

    def current():
        return view(base, extras, [(i, f) for i, f, _, _ in live])

    vectors = []
    x = point()
    _, smooth_loss, gradient = evaluate(current(), x, epsilons=epsilons, adjoints=vectors, profile=profile)
    if diagnostics is not None:
        diagnostics.update(point=x, gradient=gradient, blocks=[r[0] for r in live],
                           n_powers=len(x)-2*len(live)-1)
    baseline = gradient[-len(live):] @ x[-len(live):]
    centers = _gamma_centers_from_distance_cache(base, legal)
    ranked = []
    # Never build a second cache for a radial profile on the same geometry.
    for i in range(base.n_components):
        if expired() or len(live) >= MAX_TERMS:
            break
        for metric, names in _groups(strategy, base, i, channels or {}):
            key = i, metric
            families = [f for f in names if (i, f) not in active and not (
                decode(f)[1] == "power" and any(
                    b == i and decode(a)[:2] == (metric, "power") for b, a in active))]
            if not families:
                continue
            alternate = metric != metric_of(base.kernel_types[i])
            if alternate and key not in extras:
                gamma, values = _stream_alternate(base, build, i, families, legal[i], vectors, baseline)
                candidates = _candidates(families, gamma, legal[i])
            else:
                source, index = (extras[key], 0) if alternate else (base, i)
                peers = [(w, g, f) for b, f, g, w in live if b == i and metric_of(f) == metric]
                gamma = centers[i]
                if peers:
                    _, gamma, peer = max(peers)
                    if strategy in ("m4a", "m4c") and decode(peer)[1] == "power":
                        # Preserve the e^-1 radius when screening a sibling profile.
                        gamma = float(np.clip(gamma**(2 / decode(peer)[2]), *legal[i]))
                    elif decode(peer)[1] == "exponential":
                        gamma = float(np.clip(gamma**2, *legal[i]))
                candidates = _candidates(families, gamma, legal[i])
                values = slopes(source, index, candidates, vectors, baseline)
                del source
            ranked.extend((float(s), i, f, float(g)) for (f, g), s in zip(candidates, values))
    added, admitted_slopes = [], []
    for slope, i, family, gamma in sorted(ranked):
        if slope >= 0 or len(added) == 4 or len(live) == MAX_TERMS:
            break
        key = i, metric_of(family)
        if other_metric(base, i, family) and key not in extras:
            if len(extras) >= MAX_EXTRA_METRICS or expired():
                continue
            extras[key] = build(i, family)
        if enabled("active_set") and not other_metric(base, i, family):
            set_resident(base, i, True)
        live.append((i, family, gamma, 0.))
        added.append((i, family))
        admitted_slopes.append(slope)
    if diagnostics is not None:
        diagnostics.update(smooth_loss=smooth_loss, admitted_slopes=admitted_slopes,
                           min_slope=min((s for s, *_ in ranked), default=None), added=len(added),
                           capacity=len(active) >= MAX_TERMS)
    journal.append(dict(event="g3_screen", cycle=cycle, pruned=pruned, prune_threshold=PRUNE_WEIGHT,
                        pruned_mass=fsum(w for w in original if w < PRUNE_WEIGHT),
                        directions=ranked, added=added, extra_metrics=len(extras)))
    return current(), [i for i, _, _, _ in live], point()
