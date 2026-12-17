"""Convergence diagnostics and evaluation-limited multistart mixture search."""
import logging
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
from scipy.stats import qmc

from composite_krr.cv.memory import enabled, using
from composite_krr.data.readout import ReadoutInverse
from composite_krr.kernels.metrics import powers
from composite_krr.reporting.history import attach_random_search_history
from composite_krr.search.kite.convergence import (
    alternate_start,
    converged,
    low_gain,
    residual,
)
from composite_krr.search.kite.diagnostics import ScreenTrace, check_details, stopping_summary
from composite_krr.search.kite.distances import ScreeningDistances
from composite_krr.search.kite.multistart import _starts
from composite_krr.search.kite.objective import InvalidCandidate
from composite_krr.search.kite.refinement import Limit, Local
from composite_krr.search.kite.screening import expand
from composite_krr.search.kite.trials import Search, rebuild_distances

logger = logging.getLogger("search")


def finish_exact(search, cache, blocks, point, cycle, limit, reason):
    """Select only among exact scores, including the rescored compact incumbent."""
    search.event("g4_fp64_start", compact_mae=-search.best.best_score_, stop_reason=reason, limit=limit)
    search.stage.finish(stop_reason=reason)
    journal = search.journal
    journal.best_score = journal.best_params = journal.best_trial = None
    search.best.stage_name += "_FP64"
    search.stage = journal.stage(search.best.stage_name, requested_trials=limit, bounds=search.stage.bounds)
    search.best.cv_results_ = dict(params=[], mean_test_score=[], std_test_score=[])
    local = Local(search, cache, blocks, point, search.lead, cycle, limit)
    search.best.best_score_ = -np.inf
    local.value(point)
    if not np.isfinite(local.mae):
        raise FloatingPointError("Compact incumbent failed full-precision validation.")
    initial = local.mae
    try:
        result = local.slsqp(point)
    except Limit:
        result = "evaluation_limit"
    search.event("g4_fp64_end", initial_mae=initial, best_mae=-search.best.best_score_,
                 evaluations=local.evals, reason=result)


def competing_start(search, selected):
    """Prefer low CV error and different descriptor weights among refined starts."""
    def weights(branch):
        p = search.branches[branch][1]
        return np.asarray(p[search.prefix+"kernel_weights"])

    leader = weights(search.lead)
    candidates = []
    for branch in selected:
        if branch == search.lead:
            continue
        distance = .5 * np.abs(weights(branch)-leader).sum()
        mae = -search.branches[branch][0]
        candidates.append((mae/(1.+distance), branch, float(distance)))
    if not candidates:
        return None
    distinct = [c for c in candidates if c[2] > 1e-12]
    if not distinct:
        return None
    _, challenger, distance = min(distinct)
    search.event("g4_beam_start", leader=search.lead, challenger=challenger,
                 distance=distance, candidates=candidates)
    return challenger


def early_expansions(search, challenger, screen, budget):
    """Advance two independent incumbents. Only the global CV winner continues."""
    branches = (search.lead, challenger)
    seen = set()
    gains = []
    from composite_krr.cv.memory import mark
    for cycle in (1, 2):
        before = -search.best.best_score_
        for branch in branches:
            score, incumbent = search.branches[branch]
            search.event("g4_beam_branch", cycle=cycle, branch=branch, initial_mae=-score)
            try:
                mix, blocks, point, diag = screen(incumbent, cycle, branch=branch)
            except InvalidCandidate:
                continue
            key = (branch, tuple(blocks), tuple(mix.kernel_types), tuple(point))
            if key not in seen:
                seen.add(key)
                mark(f"refinement_{cycle}_branch_{branch}")
                local = Local(search, mix, blocks, point, branch, cycle, budget.cycle_evaluations//2)
                local.scale = max(-score, 1e-15)
                local.run(point, strategy=budget.expansion_strategy, screen=diag)
                del local
            else:
                search.event("g4_beam_duplicate", cycle=cycle, branch=branch)
            del mix
        gain = (before+search.best.best_score_)/max(before, 1e-15)
        gains.append(gain)
        search.event("g4_cycle_end", cycle=cycle, gain=gain, best_mae=-search.best.best_score_,
                     leader=search.lead, branches=branches)
    search.event("g4_beam_end", winner=search.lead,
                 scores=[(b, -search.branches[b][0]) for b in branches])
    return gains


def optimize(cache, alpha_bounds, prior, legal, seed, prefix, journal, clock, *,
             build_alternate=None, source_blocks=None, gamma_centers=None):
    source_blocks = source_blocks or tuple(range(cache.n_components))
    search = Search(cache, alpha_bounds, prior, legal, prefix, journal, clock, source_blocks)
    search.build = build_alternate
    budget = clock.limits
    n = cache.n_components
    blocks = list(range(n))
    lo, hi = np.log([alpha_bounds, *prior]).T
    sobol = qmc.Sobol(2*n+1, scramble=True, seed=seed).random_base2(7)[:96]
    weights = -np.log(np.maximum(sobol[:, n+1:], 1e-15))
    weights[::4] = 1.
    points = np.column_stack((lo + (hi-lo)*sobol[:, :n+1], weights / weights.sum(1)[:, None]))
    strategy = getattr(budget, "metric_strategy", None)
    span = np.r_[hi-lo, np.ones(n)]
    if strategy in ("m1", "m4a", "m4c"):
        cache = replace(cache, kernel_types=["power:2.0" if f == "rbf" else f for f in cache.kernel_types])
        # Identical Sobol starts to H20. Release p during gradient refinement.
        exponents = np.tile(powers(cache.kernel_types), (len(points), 1))
        points = np.column_stack((points[:, :n+1], exponents, points[:, n+1:]))
        span = np.r_[span, np.ones(exponents.shape[1])]
    if getattr(cache, "target_readout", None) is not None:
        folds = []
        for fold in cache.folds:
            inverse = fold.target_transformer
            target = fold.y_train_transformed
            readout = ReadoutInverse(inverse.transformer, target.new_tensor(inverse.scale),
                                     target.new_tensor(inverse.baseline), inverse.fitted_readout_record,
                                     inverse.training_sd)
            folds.append(replace(fold, target_transformer=readout))
        cache = replace(cache, folds=folds)
        del folds, fold
    from composite_krr.cv.memory import balance_validation, mark
    balance_validation((cache, i) for i in blocks)
    logger.info("%s | 96 Sobol candidates | %d starts | up to %d cycles",
                clock.arm.upper(), budget.starts, budget.cycles)
    mark("sobol")
    scores = [search.trial(cache, blocks, x, i, 0, 'sobol')[0] for i, x in enumerate(points)]
    mark("initial_refinement")
    valid = np.flatnonzero(np.isfinite(scores))
    if not len(valid):
        raise FloatingPointError("No valid KITE Sobol candidates. See rejection reasons in the search journal.")
    if len(valid) < budget.starts:
        raise FloatingPointError("Too few valid Sobol candidates for the requested starts.")
    selected = [int(valid[i]) for i in _starts(points[valid], np.asarray(scores)[valid], span)[:budget.starts]]
    search.event('g4_starts', selected=selected)
    search.progress('Sobol complete')
    for i in selected:
        Local(search, cache, blocks, points[i], int(i), 0, budget.initial_evaluations).run(points[i])

    search.progress('initial refinement')
    extras, gains = {}, []
    instrument = getattr(clock, "screening_diagnostics", False)
    last_check_details = None
    limit = getattr(budget, "screening_cache_bytes", 0)
    staging = None
    if limit or search.profile or instrument:
        staging = ScreeningDistances(build_alternate, limit,
                                     across_cycles=getattr(budget, "screening_cache_across_cycles", False),
                                     by_fold=getattr(budget, "screening_cache_by_fold", False),
                                     policy=getattr(budget, "screening_cache_policy", "lru"))

    def screen(screened, cycle, *, diagnostic=False, branch=None):
        try:
            return run_screen(screened, cycle, diagnostic=diagnostic, branch=branch)
        except InvalidCandidate as exc:
            search.rejected += 1
            search.event("g4_rejected", method="screen", cycle=cycle, params=screened,
                         fold=exc.fold, reason=str(exc))
            raise

    def run_screen(screened, cycle, *, diagnostic, branch):
        mark(f"screen_{cycle}")
        diag: dict = {}
        profile = getattr(clock, 'profile', None)
        trace = ScreenTrace(source_blocks) if instrument else None
        with (trace.measure(search, cache, extras, staging) if trace else nullcontext(),
              profile.phase('screen_inclusive') if profile else nullcontext()):
            mix, blocks, x = expand(cache, extras, screened, prefix, legal,
                                    build_alternate, lambda: False, journal, cycle, search.smoothing,
                                    diagnostics=diag, profile=profile, strategy=strategy, source_blocks=source_blocks,
                                    centers=gamma_centers, trace=trace, staging=staging,
                                    score_incumbent=search.score if enabled("fp64_retry") else None,
                                    screening=getattr(budget, "screening_strategy", None),
                                    restore=getattr(budget, "refinement_strategy", None) == "r3",
                                    admission=getattr(budget, "admission_strategy", None)
                                    if not diagnostic else None,
                                    channels=getattr(clock, "wasserstein_channels", {}))
        if diag.get('admission_probes'):
            search.probes += diag['admission_probes']
        search.screens += 1
        search.gradients += 1
        if trace:
            diag["screen_seconds"] = trace.cost["seconds"]
            search.event("g4_screen_cost", cycle=cycle, screen_id=search.screens,
                         branch=search.lead if branch is None else branch, diagnostic=diagnostic,
                         **trace.cost)
        return mix, blocks, x, diag

    if getattr(budget, "refinement_strategy", None) == "r3":
        challenger = competing_start(search, selected)
        if challenger is not None:
            gains = early_expansions(search, challenger, screen, budget)
        else:
            search.event("g4_beam_fallback", reason="identical_mixtures")

    reason = 'cycle_limit'
    screened = None
    restarted = False
    seen = {}
    detect_duplicates = budget.alternative_restart or clock.arm in ('g4rescue', 'g4h20')
    last_check = budget.cycles + int(budget.final_diagnostic_screen)
    for cycle in range(len(gains)+1, last_check+1):
        diagnostic = cycle > budget.cycles
        if not diagnostic and budget.low_gain_stopping and low_gain(gains):
            reason = 'low_gain'
            if not budget.final_diagnostic_screen:
                break
            diagnostic = True
        before = -search.best.best_score_
        scale = max(before, 1e-15)
        # Search.trial replaces the incumbent dict only on strict CV improvement.
        reuse = detect_duplicates and screened is search.best.best_params_
        if not reuse:
            screened = search.best.best_params_
            try:
                mix, blocks, x, diag = screen(screened, cycle, diagnostic=diagnostic)
            except InvalidCandidate:
                reason = "invalid_screen"
                break
            bounds = search.bounds(diag['blocks'])
            if diag.get("n_powers"):
                bounds = np.vstack((bounds, [[1., 2.]] * diag["n_powers"]))
            pg = residual(diag['point'], diag['gradient']/scale, bounds)
            slope = None if diag['min_slope'] is None else diag['min_slope']/scale
        passed = converged(pg, slope, gains)
        details = {}
        if instrument:
            details = dict(trial=journal.best_trial, branch=search.lead, screen_id=search.screens,
                           diagnostic=diagnostic, trigger=reason if diagnostic else None,
                           screen_seconds=0. if reuse else diag["screen_seconds"],
                           screen_evaluations=int(not reuse), last_slsqp=search.last_slsqp,
                           **check_details(pg, slope, gains))
            last_check_details = dict(cycle=cycle, projected_inf=pg, min_relative_slope=slope,
                                      converged=passed, capacity=diag["capacity"], reused_screen=reuse, **details)
        search.event('g4_check', cycle=cycle, projected_inf=pg, min_relative_slope=slope,
                     gains=gains, converged=passed, reused_screen=reuse, capacity=diag['capacity'],
                     added=diag['added'], **details)
        if passed:
            reason = 'converged'
            break
        if diagnostic:
            break
        point = x
        rescue = False
        if detect_duplicates:
            layout = (tuple(blocks), tuple(mix.kernel_types))
            key = (layout, tuple(x))
            if key in seen:
                if restarted or clock.arm == 'g4h20':
                    reason = 'duplicate_stall'
                    search.event('g4_duplicate_stop', cycle=cycle, original_cycle=seen[key])
                    break
                restarted = True
                if clock.arm == 'g4rescue':
                    rescue = True
                    search.event('g4_rescue', cycle=cycle, original_cycle=seen[key], best_mae=before)
                else:
                    point = alternate_start(x, search.bounds(blocks), seed)
                    if (layout, tuple(point)) in seen:
                        reason = 'duplicate_stall'
                        search.event('g4_duplicate_stop', cycle=cycle, original_cycle=seen[key])
                        break
                    search.event('g4_restart', cycle=cycle, original_cycle=seen[key],
                                 seed=seed, blocks=[source_blocks[i] for i in blocks], families=mix.kernel_types,
                                 original=x, alternative=point)
            seen.setdefault((layout, tuple(point)), cycle)
        mark(f"refinement_{cycle}")
        Local(search, mix, blocks, point, search.lead, cycle, budget.cycle_evaluations).run(
            point, rescue=rescue, safeguard=bool(diag['added'] and getattr(budget, 'safeguard_expansion', False)),
            strategy=getattr(budget, 'expansion_strategy', None), screen=diag)
        if not detect_duplicates or screened is not search.best.best_params_:
            del mix
        gains.append((before+search.best.best_score_)/scale)
        search.event('g4_cycle_end', cycle=cycle, gain=gains[-1], best_mae=-search.best.best_score_)
        search.progress('cycle %d/%d | +%.3f%% | %d terms',
                        cycle, budget.cycles, 100*gains[-1], len(blocks))
    if staging is not None:
        staging.clear()
    if enabled("fp64_finish"):
        # The terminal stage needs only the live mixture and fold target metadata.
        from composite_krr.search.kite.screening import prune_mixture
        params = prune_mixture(search.best.best_params_, prefix)
        blocks = [source_blocks.index(i) for i in params[prefix+"kernel_blocks"]]
        families = params[prefix+"kernel_types"]
        point = np.r_[np.log(params[prefix+"alpha"]), np.log(params[prefix+"gammas"]),
                      powers(families), params[prefix+"kernel_weights"]]
        template = replace(cache, folds=[replace(f, train_distances=[], validation_train_distances=[])
                                         for f in cache.folds])
        mix = cache = None
        extras.clear()
        mark("fp64_finish")
        with using([]):
            exact = rebuild_distances(template, blocks, families, build_alternate)
            finish_exact(search, exact, blocks, point, len(gains), budget.cycle_evaluations, reason)
    ending = {}
    if instrument:
        ending["stopping"] = stopping_summary(search, reason, last_check_details)
        journal.settings.update(ending)
    search.event('g4_end', reason=reason, gains=gains, **ending)
    search.progress('stop %s (%d rejected)', reason, search.rejected)
    search.stage.finish(stop_reason=reason)
    attach_random_search_history(search.best, scoring='neg_mean_absolute_error')
    return search.best
