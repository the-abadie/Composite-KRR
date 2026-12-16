"""Account for trial evaluations and rebuild winning distance blocks."""
import logging
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from composite_krr.cv.memory import enabled, using
from composite_krr.kernels.metrics import at_point, metric_of
from composite_krr.search.evidence import split_statistics
from composite_krr.search.kite.convergence import GAIN_TOL, PG_TOL, SLOPE_TOL
from composite_krr.search.kite.objective import FoldCholeskyError, InvalidCandidate, _fold_scale, evaluate, fold_mean

logger = logging.getLogger("search")


def rebuild_distances(template, blocks, families, build, *, fold_index=None):
    """Recompute unique geometries from source features, retaining the original target transforms."""
    sources = {}
    keys = []
    for block, family in zip(blocks, families, strict=True):
        key = block, metric_of(family)
        if key not in sources:
            sources[key] = build(block, family, fold_index=fold_index)
        keys.append(key)
    folds = template.folds if fold_index is None else [template.folds[fold_index]]
    return replace(template, kernel_types=list(families), names=[sources[k].names[0] for k in keys],
                   folds=[replace(fold,
                       train_distances=[sources[k].folds[j].train_distances[0] for k in keys],
                       validation_train_distances=[sources[k].folds[j].validation_train_distances[0] for k in keys])
                          for j, fold in enumerate(folds)])


class Search:
    def __init__(self, base, alpha_bounds, prior, legal, prefix, journal, clock, source_blocks=None):
        self.source_blocks = source_blocks or tuple(range(base.n_components))
        self.alpha_bounds, self.legal, self.prefix = alpha_bounds, legal, prefix
        self.journal, self.clock = journal, clock
        self.refinement = getattr(clock.limits, "refinement_strategy", None)
        self.branches = {}
        self.profile = getattr(clock, 'profile', None)
        self.last_progress = 0.0
        self.smoothing = [1e-4*_fold_scale(f) for f in base.folds]
        self.gradients = self.screens = self.rejected = self.probes = self.retries = 0
        self.last_slsqp = None
        self.slsqp_stats = dict(calls=0, successes=0, success_no_step=0,
                                success_high_residual=0, success_no_step_high_residual=0,
                                success_unknown_residual=0)
        journal.settings["slsqp"] = self.slsqp_stats
        self.best = SimpleNamespace(stage_name=clock.arm.upper(), best_score_=-np.inf,
                                    cv_results_=dict(params=[], mean_test_score=[], std_test_score=[]))
        self.stage = journal.stage(self.best.stage_name, requested_trials=None,
                                   bounds=dict(alpha=alpha_bounds, gamma=legal, prior=prior))
        self.event('g4_start', limits=clock.limits.model_dump(), smoothing=self.smoothing,
                   projected_tol=PG_TOL, slope_tol=SLOPE_TOL, gain_tol=GAIN_TOL)

    def bounds(self, blocks):
        return np.log([self.alpha_bounds, *(self.legal[i] for i in blocks)])

    def counts(self):
        return dict(elapsed_seconds=perf_counter()-self.clock.started,
                    objective_evaluations=self.journal.n_trials+self.screens+self.rejected+self.probes,
                    admission_probes=self.probes, fp64_retries=self.retries,
                    gradient_evaluations=self.gradients, screens=self.screens)

    def event(self, event, **kwargs):
        if event == 'g4_slsqp_end':
            stats = self.slsqp_stats
            stats['calls'] += 1
            if getattr(self.clock, "screening_diagnostics", False):
                self.last_slsqp = dict(call=stats["calls"], incumbent_trial=self.journal.best_trial,
                    **{k: kwargs[k] for k in ("branch", "cycle", "status", "success", "reason",
                                               "end_projected_inf", "success_high_residual")})
                kwargs.update(call=stats["calls"], incumbent_trial=self.journal.best_trial)
            if kwargs['success']:
                stats['successes'] += 1
                stats['success_no_step'] += kwargs['success_no_step']
                stats['success_high_residual'] += kwargs['success_high_residual']
                stats['success_no_step_high_residual'] += kwargs['success_no_step'] and kwargs['success_high_residual']
                stats['success_unknown_residual'] += kwargs['end_projected_inf'] is None
        self.journal.append(dict(event=event, **self.counts(), **kwargs))

    def progress(self, label, *args):
        self.last_progress = perf_counter() - self.clock.started
        logger.info("%.0fs | %d trials | best CV MAE %.6g | " + label,
                    self.last_progress, self.journal.n_trials, -self.best.best_score_, *args)

    def score(self, cache, blocks, x, vectors, *, deferred=False, method="screen"):
        try:
            return evaluate(cache, x, gradient=vectors is not None, epsilons=self.smoothing,
                            adjoints=vectors, defer_gradient=deferred, profile=self.profile)
        except FoldCholeskyError as exc:
            if not enabled("fp64_retry"):
                raise
            failed_fold = exc.fold
        # Release the exception traceback and discard partial compact adjoints first.
        if vectors is not None:
            vectors.clear()
        self.retries += 1
        self.event("g4_fp64_retry", method=method, fold=failed_fold, retry=self.retries,
                   blocks=[self.source_blocks[i] for i in blocks], point=x, families=cache.kernel_types)
        results = []
        with using([]):
            for i in range(len(cache.folds)):
                exact = rebuild_distances(cache, blocks, cache.kernel_types, self.build, fold_index=i)
                try:
                    results.append(evaluate(exact, x, gradient=vectors is not None,
                                            epsilons=[self.smoothing[i]], adjoints=vectors, profile=self.profile))
                except (FoldCholeskyError, InvalidCandidate) as exc:
                    raise type(exc)(i, str(exc)) from exc
                del exact
        errors, losses, gradients = zip(*results)
        gradient = fold_mean(gradients)
        if deferred:
            vectors.exact_gradient = gradient
        errors = np.concatenate(errors)
        self.event("g4_fp64_recovered", method=method, fold=failed_fold, retry=self.retries, mae=float(fold_mean(errors)))
        return errors, float(fold_mean(losses)), gradient

    def trial(self, cache, blocks, x, branch, cycle, method, vectors=None):
        cache = at_point(cache, x)
        n = len(blocks)
        params = dict(alpha=float(np.exp(x[0])), gammas=np.exp(x[1:n+1]).tolist(),
                      kernel_weights=x[-n:].tolist(), kernel_types=list(cache.kernel_types),
                      kernel_blocks=[self.source_blocks[i] for i in blocks])
        try:
            errors, loss, _ = self.score(cache, blocks, x, vectors, deferred=vectors is not None, method=method)
        except (FoldCholeskyError, InvalidCandidate) as exc:
            self.rejected += 1
            if vectors is not None:
                vectors.clear()
            self.event('g4_rejected', branch=int(branch), cycle=cycle, method=method,
                       fold=exc.fold, params=params, reason=str(exc))
            return np.inf, np.inf
        counts = self.counts()
        counts['objective_evaluations'] += 1
        self.stage.trial(params, -errors, branch=int(branch), cycle=cycle, method=method,
                         smooth_loss=loss, **counts)
        full = {self.prefix+k: v for k, v in params.items()}
        score, std = split_statistics(-errors)
        history = self.best.cv_results_
        history['params'].append(full)
        history['mean_test_score'].append(score)
        history['std_test_score'].append(std)
        if self.refinement == 'r3' and cycle <= 2:
            if branch not in self.branches or score > self.branches[branch][0]:
                self.branches[branch] = (score, full)
        if score > self.best.best_score_:
            self.best.best_score_, self.best.best_params_, self.best.best_split_scores_ = score, full, -errors
            self.lead = int(branch)
        if counts['elapsed_seconds'] - self.last_progress >= 60:
            self.progress("%s, cycle %d", method, cycle)
        return -score, loss
