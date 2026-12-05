"""Active-set family mixtures for exact KRR. Only fold vectors survive a screen solve."""
from dataclasses import replace

import numpy as np

from composite_krr.bandwidth import (
    _gamma_center_from_distance_medians, _gamma_centers_from_distance_cache, _positive_finite_median,
)
from composite_krr.packed_distances import dense_distance

FAMILIES = ("rbf", "laplacian", "matern32", "matern52", "rational_quadratic")
MAX_TERMS = 16
MAX_EXTRA_METRICS = 3


def other_metric(base, block, family):
    return (family == "laplacian") != (base.kernel_types[block] == "laplacian")


def view(base, extras, terms):
    """Alias packed fold distances by descriptor and metric, including repeated terms."""
    sources = [(extras[i], 0) if other_metric(base, i, family) else (base, i)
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
        def dot(dist, left):
            # For host-staged candidates only the current matrix enters VRAM.
            data = dist[index].to(device=c.device, dtype=c.dtype)
            return _contract([data] * count, left, c, gammas, [0.] * count,
                             families, weights_only=True)
        total = total + (dot(fold.validation_train_distances, g) - dot(fold.train_distances, v))
    result = (total / len(vectors)).cpu().numpy() - baseline
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite G3 directional derivative.")
    return result


def _stream_alternate(base, build, i, families, bounds, vectors, baseline):
    """Stage a single candidate in RAM until all fold medians determine gamma."""
    medians, staged = [], []
    for j in range(len(vectors)):
        source = build(i, families[0], fold_index=j)
        fold, = source.folds
        train, = fold.train_distances
        valid, = fold.validation_train_distances
        medians.append(_positive_finite_median(dense_distance(train), device=valid.device))
        staged.append(replace(fold, train_distances=[train.to(device="cpu", dtype=train.dtype)],
                              validation_train_distances=[valid.cpu()]))
        del source, fold, train, valid
    gamma = _gamma_center_from_distance_medians(medians, bounds)

    candidates = [(f, gamma) for f in families]
    return gamma, slopes(replace(base, folds=staged), 0, candidates, vectors, baseline)


def expand(base, extras, params, prefix, legal, build, expired, journal, cycle, epsilons, *,
           diagnostics=None, profile=None):
    """Prune zeroes, rank inactive families with one shared adjoint per fold and admit up to four."""
    from g1 import evaluate
    entries = list(zip(params[prefix+"kernel_blocks"], params[prefix+"kernel_types"],
                       params[prefix+"gammas"], params[prefix+"kernel_weights"], strict=True))
    live = [(i, f, gamma, w) for i, f, gamma, w in entries if w > 0.]
    active = {(i, f) for i, f, _, _ in live}
    needed = {i for i, f in active if other_metric(base, i, f)}
    for i in list(extras):
        if i not in needed:
            del extras[i]

    def point():
        return np.r_[np.log(params[prefix+"alpha"]), np.log([r[2] for r in live]),
                     [r[3] for r in live]]

    def current():
        return view(base, extras, [(i, f) for i, f, _, _ in live])

    vectors = []
    x = point()
    _, _, gradient = evaluate(current(), x, epsilons=epsilons, adjoints=vectors, profile=profile)
    if diagnostics is not None:
        diagnostics.update(point=x, gradient=gradient, blocks=[r[0] for r in live])
    baseline = gradient[-len(live):] @ x[-len(live):]
    centers = _gamma_centers_from_distance_cache(base, legal)
    ranked = []
    # Screen the resident distances first. Stream other metrics one descriptor at a time.
    for alternate in (False, True):
        for i in range(base.n_components):
            if expired() or len(live) >= MAX_TERMS:
                break
            families = [f for f in FAMILIES if (i, f) not in active
                        and other_metric(base, i, f) == alternate]
            if not families:
                continue
            if alternate and i not in extras:
                # An absent metric cannot have an active peer.
                gamma, values = _stream_alternate(base, build, i, families, legal[i], vectors, baseline)
            else:
                source, index = (extras[i], 0) if alternate else (base, i)
                peers = [(w, gamma) for b, f, gamma, w in live
                         if b == i and other_metric(base, i, f) == alternate]
                gamma = max(peers)[1] if peers else centers[i]
                candidates = [(f, gamma) for f in families]
                values = slopes(source, index, candidates, vectors, baseline)
                del source
            ranked.extend((float(s), i, f, float(gamma)) for f, s in zip(families, values))
    added = []
    for slope, i, family, gamma in sorted(ranked):
        if slope >= 0 or len(added) == 4 or len(live) == MAX_TERMS:
            break
        if other_metric(base, i, family) and i not in extras:
            if len(extras) >= MAX_EXTRA_METRICS or expired():
                continue
            extras[i] = build(i, family)
        live.append((i, family, gamma, 0.))
        added.append((i, family))
    if diagnostics is not None:
        diagnostics.update(min_slope=min((s for s, *_ in ranked), default=None), added=len(added),
                           capacity=len(active) >= MAX_TERMS)
    journal.append(dict(event="g3_screen", cycle=cycle, pruned=len(entries)-len(active),
                        directions=ranked, added=added, extra_metrics=len(extras)))
    return current(), [i for i, _, _, _ in live], point()
