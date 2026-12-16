"""Active-set family mixtures for exact KRR. Only fold vectors survive a screen solve."""
from dataclasses import replace
from math import fsum

import numpy as np

from composite_krr.cv.memory import balance_validation, enabled, record_transfer, set_resident
from composite_krr.kernels.bandwidth import (
    _gamma_center_from_distance_medians,
    _gamma_centers_from_distance_cache,
)
from composite_krr.kernels.metrics import decode, families_for, metric_of, powers
from composite_krr.search.kite.distances import ScreeningDistances
from composite_krr.search.kite.objective import FoldCholeskyError, InvalidCandidate, fold_mean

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


def _sources(base, extras, terms):
    return [(extras[i, metric_of(family)], 0) if other_metric(base, i, family) else (base, i)
            for i, family in terms]


def view(base, extras, terms):
    """Alias packed fold distances by descriptor and metric, including repeated terms."""
    sources = _sources(base, extras, terms)
    folds = []
    for j, fold in enumerate(base.folds):
        folds.append(replace(fold,
            train_distances=[src.folds[j].train_distances[k] for src, k in sources],
            validation_train_distances=[src.folds[j].validation_train_distances[k] for src, k in sources]))
    return replace(base, folds=folds, names=[base.names[i] for i, _ in terms],
                   kernel_types=[family for _, family in terms])


def slopes(source, index, candidates, vectors, baseline, *, staging=None):
    """Derivative along (1-t)K + t K_new, at fixed alpha, averaged across folds."""
    from composite_krr.search.kite.gradients import _contract
    families, gammas = zip(*candidates)
    count = len(candidates)
    total = 0.
    for fold, (c, g, v) in zip(source.folds, vectors, strict=True):
        def dot(dist, left, validation=False):
            # For host-staged candidates only the current matrix enters VRAM.
            data = dist[index]
            stream = validation and enabled("stream_validation")
            if staging is not None and data.device != c.device:
                # Streamed validation is read once per candidate by _contract.
                staging.stats["h2d_bytes"] += data.nbytes * (count if stream else 1)
            if not stream:
                record_transfer(data, c.device)
                data = data.to(device=c.device, dtype=c.dtype)
            return _contract([data] * count, left, c, gammas, [0.] * count,
                             families, weights_only=True)
        total = total + (dot(fold.validation_train_distances, g, True) - dot(fold.train_distances, v))
    result = (total / len(vectors)).cpu().numpy() - baseline
    if not np.isfinite(result).all():
        raise InvalidCandidate(None, "Nonfinite G3 directional derivative.")
    return result


def _scales(family, center, bounds, factors):
    # Clipping can collapse several probes onto one legal endpoint.
    return list(dict.fromkeys((family, float(np.clip(center * factor, *bounds))) for factor in factors))


def _candidates(families, gamma, bounds, multiscale=False):
    result = []
    for f in families:
        center = float(np.clip(np.sqrt(gamma), *bounds)) if decode(f)[1] == "exponential" else gamma
        if multiscale:
            result.extend(_scales(f, center, bounds, (1., .1, 10.)))
        else:
            result.append((f, center))
    return result


def _repeat_candidates(peers, bounds):
    """Offer a second scale only for singleton profiles on this block and metric."""
    profiles = {}
    for _, gamma, family in peers:
        profiles.setdefault(decode(family)[:2], []).append((family, gamma))
    result = []
    for terms in profiles.values():
        if len(terms) == 1:
            family, gamma = terms[0]
            # Retain the fitted power exponent so only bandwidth changes at admission.
            result.extend((f, g) for f, g in _scales(family, gamma, bounds, (.1, 10.))
                          if not np.isclose(g, gamma, rtol=1e-12, atol=0.))
    return result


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


def _stream_alternate(base, build, i, families, bounds, vectors, baseline, multiscale=False, *, staging=None):
    staging = staging or ScreeningDistances(build)
    entry = staging.stage(i, families[0], len(vectors))
    gamma = _gamma_center_from_distance_medians(entry.medians, bounds)
    candidates = _candidates(families, gamma, bounds, multiscale)
    folds = [replace(f, train_distances=[train], validation_train_distances=[valid])
             for f, (train, valid) in zip(base.folds, entry.matrices, strict=True)]
    return gamma, slopes(replace(base, folds=folds), 0, candidates, vectors, baseline, staging=staging)


def _quadratic(loss, slope, step, observed):
    """Return curvature, proposed mass and bounded predicted loss reduction."""
    if observed is None:
        return None, 0., 0.
    remainder = observed - loss - slope*step
    curvature = 2*remainder / step**2
    if remainder <= 32*np.finfo(float).eps*max(abs(loss), abs(observed), abs(slope*step)):
        gain = max(0., loss-observed)
        return curvature, step if gain else 0., gain
    mass = min(-slope/curvature, 4*step)
    return curvature, mass, -mass*(slope + .5*curvature*mass)


def _probe(cache, point, epsilons, profile, journal, cycle):
    """Screening only. A failed factorization cannot win admission or initialization."""
    from composite_krr.search.kite.objective import evaluate
    try:
        errors, loss, _ = evaluate(cache, point, gradient=False, epsilons=epsilons, profile=profile)
    except (FoldCholeskyError, InvalidCandidate) as exc:
        journal.append(dict(event="g4_probe_rejected", cycle=cycle, point=point,
                            fold=exc.fold, reason=str(exc)))
        return None, None
    return float(fold_mean(errors)), float(loss)


def _rerank(base, extras, live, ranked, build, loss, evaluate_terms):
    # Probe a single temporary geometry at a time, sharing it among sibling profiles.
    shortlist = []
    groups = {}
    for candidate in sorted(ranked):
        slope, i, family, gamma = candidate
        if slope >= 0 or len(shortlist) == 8:
            break
        key = i, metric_of(family)
        if other_metric(base, i, family) and key not in extras and len(extras) >= MAX_EXTRA_METRICS:
            continue
        shortlist.append(candidate)
        groups.setdefault(key, []).append(candidate)
    records = {}
    for key, siblings in groups.items():
        i, metric = key
        alternate = metric != metric_of(base.kernel_types[i])
        temporary = alternate and key not in extras
        restore = not alternate and enabled("active_set") and not any(
            b == i and metric_of(f) == metric for b, f, _, _ in live)
        if temporary:
            extras[key] = build(i, siblings[0][2])
        if restore:
            set_resident(base, i, True)
        try:
            for candidate in siblings:
                slope, _, family, gamma = candidate
                step = float(np.clip(.01*loss / -slope, 1e-12, .01))
                trial = [(b, f, g, w*(1-step)) for b, f, g, w in live]
                mae, observed = evaluate_terms(trial + [(i, family, gamma, step)])
                curvature, mass, gain = _quadratic(loss, slope, step, observed)
                records[candidate] = dict(candidate=candidate, step=step, mae=mae,
                    smooth_loss=observed, curvature=curvature, mass=mass, predicted_gain=gain)
        finally:
            if temporary:
                del extras[key]
            if restore:
                set_resident(base, i, False)
    # Keep the slope order as a tie breaker. If several shortlisted profiles
    # compete for the last geometry, fill spare slots from the remaining slopes.
    order = sorted(shortlist, key=lambda c: -records[c]['predicted_gain'])
    order = [c for c in order if records[c]['mae'] is not None]
    order.extend(c for c in sorted(ranked) if c not in records)
    return order, records


def _joint_start(x, n, masses, incumbent, probe):
    """Transfer at most 10% of the incumbent mass and compare in original units."""
    masses = np.asarray(masses, dtype=float)
    best, best_mae, fraction, attempts = x, incumbent, 0., []
    if masses.sum() > 0:
        masses = masses * min(1., .1/masses.sum())
        for scale in (1., .1, .01, .001):
            trial = x.copy()
            trial[-n:] *= 1 - scale*masses.sum()
            trial[-len(masses):] = scale*masses
            mae, _ = probe(trial)
            attempts.append(dict(fraction=scale, mae=mae))
            if mae is not None and mae < best_mae:
                best, best_mae, fraction = trial, mae, scale
    return best, fraction, attempts


def expand(base, extras, params, prefix, legal, build, expired, journal, cycle, epsilons, *,
           diagnostics=None, profile=None, strategy=None, channels=None, admission=None, source_blocks=None,
           restore=False, screening=None, centers=None, score_incumbent=None, trace=None, staging=None):
    """Prune zeroes, rank inactive families with one shared adjoint per fold and admit up to four."""
    from composite_krr.search.kite.objective import evaluate

    if trace and staging is None:
        staging = ScreeningDistances(build)
    if staging is not None:
        staging.start_screen(trace)

    def promote(index, family, purpose="admit"):
        if staging is None:
            return build(index, family)
        return staging.promote(base, index, family, purpose)

    original = params[prefix+"kernel_weights"]
    params = prune_mixture(params, prefix)
    # Public parameters and journal entries always refer to the original descriptor order.
    source_blocks = source_blocks or tuple(range(base.n_components))
    indices = [source_blocks.index(i) for i in params[prefix+"kernel_blocks"]]
    channels = {j: channels[i] for j, i in enumerate(source_blocks) if channels and i in channels}
    live = list(zip(indices, params[prefix+"kernel_types"],
                    params[prefix+"gammas"], params[prefix+"kernel_weights"], strict=True))
    pruned = len(original) - len(live)
    active = {(i, f) for i, f, _, _ in live}
    metric_limit = {"s1": 5, "s2": 8, "s2b2": 8}.get(screening, MAX_EXTRA_METRICS)
    repeat_scales = screening in ("b2", "b3", "s2b2")
    multiscale = screening == "b3"
    needed = {(i, metric_of(f)) for i, f in active if other_metric(base, i, f)}
    for i in list(extras):
        if i not in needed:
            del extras[i]

    if enabled("active_set"):
        live_base = {i for i, f in active if not other_metric(base, i, f)}
        for i in range(base.n_components):
            if i not in live_base:
                set_resident(base, i, False)
        # A different R3 branch may have evicted an incumbent geometry.
        if restore:
            for i in sorted(live_base):
                set_resident(base, i, True)
    if restore:
        for i, family, _, _ in live:
            key = i, metric_of(family)
            if key in needed and key not in extras:
                extras[key] = promote(i, family, "restore")

    def point(terms):
        return np.r_[np.log(params[prefix+"alpha"]), np.log([r[2] for r in terms]),
                     powers([r[1] for r in terms]), [r[3] for r in terms]]

    def current(terms):
        return view(base, extras, [(i, f) for i, f, _, _ in terms])

    def rebalance():
        balance_validation(_sources(base, extras, [(i, f) for i, f, _, _ in live]))

    rebalance()
    vectors = []
    x = point(live)
    if score_incumbent is None:
        errors, smooth_loss, gradient = evaluate(current(live), x, epsilons=epsilons, adjoints=vectors, profile=profile)
    else:
        errors, smooth_loss, gradient = score_incumbent(current(live), [r[0] for r in live], x, vectors)
    if diagnostics is not None:
        diagnostics.update(point=x, gradient=gradient, blocks=[r[0] for r in live],
                           n_powers=len(x)-2*len(live)-1)
    baseline = gradient[-len(live):] @ x[-len(live):]
    if centers is None:
        centers = _gamma_centers_from_distance_cache(base, legal)
    ranked = []
    # Never build a second cache for a radial profile on the same geometry.
    for i in range(base.n_components):
        if expired() or len(live) >= MAX_TERMS:
            break
        for metric, names in _groups(strategy, base, i, channels):
            key = i, metric
            families = [f for f in names if (i, f) not in active and not (
                decode(f)[1] == "power" and any(
                    b == i and decode(a)[:2] == (metric, "power") for b, a in active))]
            peers = [(w, g, f) for b, f, g, w in live if b == i and metric_of(f) == metric]
            repeats = _repeat_candidates(peers, legal[i]) if repeat_scales else []
            if not families and not repeats:
                continue
            alternate = metric != metric_of(base.kernel_types[i])
            if alternate and key not in extras:
                gamma, values = _stream_alternate(base, build, i, families, legal[i], vectors, baseline,
                                                  multiscale, staging=staging)
                candidates = _candidates(families, gamma, legal[i], multiscale)
            else:
                source, index = (extras[key], 0) if alternate else (base, i)
                if trace:
                    trace.hits["extra" if alternate else "base"] += 1
                gamma = centers[i]
                if peers:
                    _, gamma, peer = max(peers)
                    if strategy in ("m4a", "m4c") and decode(peer)[1] == "power":
                        # Preserve the e^-1 radius when screening a sibling profile.
                        gamma = float(np.clip(gamma**(2 / decode(peer)[2]), *legal[i]))
                    elif decode(peer)[1] == "exponential":
                        gamma = float(np.clip(gamma**2, *legal[i]))
                candidates = _candidates(families, gamma, legal[i], multiscale) + repeats
                values = slopes(source, index, candidates, vectors, baseline)
                del source
            ranked.extend((float(s), i, f, float(g)) for (f, g), s in zip(candidates, values))
    order, records = sorted(ranked), {}
    if admission:
        def evaluate_terms(terms):
            return _probe(current(terms), point(terms), epsilons, profile, journal, cycle)
        order, records = _rerank(base, extras, live, ranked, lambda i, f: promote(i, f, "probe"),
                                 smooth_loss, evaluate_terms)
    added, admitted_slopes, masses = [], [], []
    admitted_profiles = set()
    for slope, i, family, gamma in order:
        if slope >= 0 or len(added) == 4 or len(live) == MAX_TERMS:
            break
        key = i, metric_of(family)
        profile_key = (i, *decode(family)[:2])
        if repeat_scales and profile_key in admitted_profiles:
            continue
        if other_metric(base, i, family) and key not in extras:
            if len(extras) >= metric_limit or expired():
                continue
            extras[key] = promote(i, family)
        if enabled("active_set") and not other_metric(base, i, family) and i not in live_base:
            set_resident(base, i, True)
            live_base.add(i)
        live.append((i, family, gamma, 0.))
        rebalance()
        admitted_profiles.add(profile_key)
        added.append((i, family))
        admitted_slopes.append(slope)
        masses.append(records.get((slope, i, family, gamma), {}).get("mass", 0.))
    mix, start = current(live), point(live)

    def public_candidate(candidate):
        slope, i, family, gamma = candidate
        return slope, source_blocks[i], family, gamma

    added = [(source_blocks[i], family) for i, family in added]
    if admission:
        incumbent = float(fold_mean(errors))
        fraction, attempts = 0., []
        if admission == "c1b":
            start, fraction, attempts = _joint_start(start, len(live), masses, incumbent,
                lambda trial: _probe(mix, trial, epsilons, profile, journal, cycle))
        if diagnostics is not None:
            diagnostics["admission_probes"] = len(records) + len(attempts)
        journal.append(dict(event="g4_admission", cycle=cycle, strategy=admission,
            incumbent_mae=incumbent, smooth_loss=smooth_loss,
            probes=[dict(r, candidate=public_candidate(c)) for c, r in records.items()],
            added=added, joint=attempts, fraction=fraction, initial_weights=start[-len(live):]))
    if diagnostics is not None:
        diagnostics.update(smooth_loss=smooth_loss, admitted_slopes=admitted_slopes,
                           min_slope=min((s for s, *_ in ranked), default=None), added=len(added),
                           capacity=len(live) - len(added) >= MAX_TERMS)
    evidence = {"distances": staging.finish_screen()} if staging is not None else {}
    journal.append(dict(event="g3_screen", **evidence, cycle=cycle, pruned=pruned, prune_threshold=PRUNE_WEIGHT,
                        pruned_mass=fsum(w for w in original if w < PRUNE_WEIGHT),
                        directions=[public_candidate(c) for c in ranked], added=added, extra_metrics=len(extras),
                        **(dict(screening_strategy=screening, metric_limit=metric_limit,
                                added_gammas=[r[2] for r in live[len(live)-len(added):]]) if screening else {})))
    return mix, [i for i, _, _, _ in live], start
