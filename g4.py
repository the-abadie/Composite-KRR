"""Convergence diagnostics and evaluation-limited multistart mixture search."""
import logging
from contextlib import nullcontext
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

from composite_krr.kernels.metrics import at_point, powers, metric_of
from composite_krr.cv_memory import enabled, using
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from composite_krr.backends.torch_runtime import require_torch
from g1 import FoldCholeskyError, _contract, _fold_scale, _starts, evaluate
from g3 import PRUNE_WEIGHT, expand
from composite_krr.data.readout import ReadoutInverse
from composite_krr.reporting.history import attach_random_search_history

logger = logging.getLogger("search")

PG_TOL = 1e-4
SLOPE_TOL = 1e-4
GAIN_TOL = 1e-3


def simplex(w):
    """Euclidean projection onto the nonnegative unit simplex."""
    # At large offsets subtracting one can round back to the maximum,
    # leaving no active coordinate. Translation preserves the projection.
    if np.max(np.abs(w)) >= 2.**50:
        w = np.maximum(w - w.max(), -1.)
    ordered = np.sort(w)[::-1]
    shifts = (ordered.cumsum() - 1.) / np.arange(1, len(w)+1)
    return np.maximum(w - shifts[np.flatnonzero(ordered > shifts)[-1]], 0.)


def project(x, bounds):
    k = len(bounds)
    return np.r_[np.clip(x[:k], *bounds.T), simplex(x[k:])]


def alternate_start(x, bounds, seed):
    """Move log scales inward at bounds and give newly screened terms positive mass."""
    rng = np.random.default_rng(seed)
    k = len(bounds)
    step = rng.normal(size=k)
    lo, hi = bounds.T
    step = np.where((x[:k]+step < lo) | (x[:k]+step > hi), -step, step)
    return np.r_[np.clip(x[:k]+step, lo, hi), .9*x[k:]+.1/(len(x)-k)]


def diagonal_simplex(w, steps):
    """Project under Adam's diagonal metric, giving w_i - lambda * step_i."""
    order = np.argsort(-(w / steps))
    shifts = (np.cumsum(w[order])-1.) / np.cumsum(steps[order])
    active = w[order] > shifts * steps[order]
    result = np.maximum(w - shifts[np.flatnonzero(active)[-1]] * steps, 0.)
    return result / result.sum()


def normalized_objective(z, k, value, jac):
    """L-BFGS-B box coordinates. The radial penalty fixes the redundant scale."""
    raw = z[k:]
    total = raw.sum()
    if total <= 1e-12:
        # Reject the undefined all-zero ray and point the solver back into the box.
        return 1e20, np.r_[np.zeros(k), -np.ones_like(raw)]
    w = raw/total
    x = np.r_[z[:k], w]
    loss = value(x)
    gradient = jac(x).copy()
    dw = gradient[k:]
    dw[:] = (dw - dw @ w)/total + (total-1.)
    return loss + .5*(total-1.)**2, gradient


def residual(x, grad, bounds):
    return float(np.max(np.abs(x - project(x - grad, bounds))))


def converged(pg, slope, gains):
    return (pg <= PG_TOL and slope is not None and slope >= -SLOPE_TOL
            and len(gains) >= 2 and max(gains[-2:]) < GAIN_TOL)


def low_gain(gains):
    """Check fractional reductions in incumbent CV MAE after complete cycles."""
    return len(gains) >= 2 and (gains[-1] < 0.0025 or max(gains[-2:]) < 0.005)


def deferred_gradient(cache, x, vectors, *, profile=None):
    """Contract cached adjoints only when a line search actually requests the Jacobian."""
    torch = require_torch()
    with torch.no_grad():
        n = cache.n_components
        cache = at_point(cache, x)
        params = vectors[0][0].new_tensor(x)
        alpha, gamma, weights = params[0].exp(), params[1:n+1].exp(), params[-n:]
        zero = np.asarray(x[-n:]) == 0
        if profile:
            skipped = int(zero.sum())
            profile.terms['bandwidth'] += 2 * len(vectors) * (n - skipped)
            profile.terms['bandwidth_skipped'] += 2 * len(vectors) * skipped
        rows = []
        for fold, (c, g, v) in zip(cache.folds, vectors, strict=True):
            args = (gamma, weights, cache.kernel_types)
            with profile.phase('gradient') if profile else nullcontext():
                d = _contract(fold.validation_train_distances, g, c, *args, zero=zero)
                d -= _contract(fold.train_distances, v, c, *args, zero=zero)
            rows.append(torch.cat(((-alpha * v.dot(c)).reshape(1), d)))
        grad = torch.stack(rows).mean(dim=0).cpu().numpy()
        if profile:
            profile.collect()
    if not np.isfinite(grad).all():
        raise FloatingPointError("Nonfinite G4 gradient")
    return grad


class Limit(Exception):
    pass


class TrialVectors(list):
    """A retry contracts the exact gradient before releasing its temporary distances."""
    exact_gradient = None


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


class Local:
    """One local search. Keep only the latest fold vectors, never dense factors."""
    def __init__(self, search, cache, blocks, point, branch, cycle, limit):
        self.search, self.cache, self.blocks = search, cache, blocks
        self.bounds = search.bounds(blocks)
        if blocks and len(point) > 2*len(blocks)+1:
            self.bounds = np.vstack((self.bounds, [[1., 2.]] * len(powers(cache.kernel_types))))
        self.branch, self.cycle, self.limit = branch, cycle, limit
        self.scale = max(-search.best.best_score_, 1e-15)
        self.best_x, self.best_mae = point.copy(), np.inf
        self.last = self.grad = None
        self.evals = self.grads = 0
        self.method = 'slsqp'
        self.strategy = None
        self.refinement = getattr(search, "refinement", None)
        self.adam_squares = np.zeros_like(point)
        self.adam_samples = 0

    def trial_point(self, x):
        x = project(x, self.bounds)
        if self.search.clock.limits.prune_trial_weights is True:
            weights = x[len(self.bounds):]
            tiny = (weights > 0) & (weights < PRUNE_WEIGHT)
            if tiny.any():
                weights[tiny] = 0.
                weights /= weights.sum()
        return x

    def value(self, x):
        x = self.trial_point(x)
        if self.last is None or not np.array_equal(x, self.last):
            if self.evals >= self.limit:
                raise Limit
            self.vectors = TrialVectors()
            mae, loss = self.search.trial(self.cache, self.blocks, x, self.branch, self.cycle,
                                          self.method, self.vectors)
            self.last, self.loss, self.grad = x, loss/self.scale, None
            self.mae = mae
            self.evals += 1
            if not np.isfinite(mae):
                # Give the line search a finite penalty pointing back to a
                # valid iterate. No fake scores or partial adjoints enter CV.
                delta = x - self.best_x
                self.loss = 1e6 + delta @ delta
                self.grad = 2 * delta
            elif mae < self.best_mae:
                self.best_x, self.best_mae = x.copy(), mae
        return self.loss

    def jac(self, x):
        self.value(x)
        if self.grad is None:
            gradient = self.vectors.exact_gradient
            if gradient is None:
                gradient = deferred_gradient(self.cache, self.last, self.vectors, profile=self.search.profile)
            self.grad = gradient / self.scale
            if self.refinement == "r1b" and self.method == "adam":
                centered = self.grad.copy()
                centered[len(self.bounds):] -= centered[len(self.bounds):].mean()
                self.adam_squares += centered**2
                self.adam_samples += 1
            self.grads += 1
            self.search.gradients += 1
            self.search.event('g4_gradient', trial=self.search.journal.n_trials, method=self.method,
                              projected_inf=residual(self.last, self.grad, self.bounds))
        return self.grad.copy()

    def slsqp(self, point):
        k = len(self.bounds)
        jac = np.r_[np.zeros(k), np.ones(len(point)-k)]
        # R1b solves in z coordinates with x = point + D*z. The identity
        # Hessian in z gives an initial inverse metric D^2 in physical units.
        scaled = self.refinement == "r1b" and self.adam_samples > 0
        bounds = [*self.bounds, *([(0., 1.)]*(len(point)-k))]
        if scaled:
            rms = np.sqrt(self.adam_squares / self.adam_samples)
            diagonal = 1. / np.sqrt(np.clip(rms, .01, 1e6))
            bounds = (np.asarray(bounds) - point[:, None]) / diagonal[:, None]
            jac = jac * diagonal
            self.search.event('g4_scaling', cycle=self.cycle, branch=self.branch,
                              samples=self.adam_samples, diagonal=diagonal)

        def physical(z):
            return point + diagonal*z if scaled else z

        constraint = dict(type="eq", fun=lambda z: physical(z)[k:].sum()-1., jac=lambda z: jac)
        start = self.trial_point(point)
        evals, grads = self.evals, self.grads
        start_mae = start_pg = last_pg = last_jac_x = None
        moved = False

        def objective(x):
            nonlocal start_mae, moved
            loss = self.value(physical(x))
            if np.array_equal(self.last, start):
                if start_mae is None:
                    start_mae = self.mae
            else:
                moved = True
            return loss

        def gradient(x):
            nonlocal start_pg, last_pg, last_jac_x
            g = self.jac(physical(x))
            last_jac_x = self.last.copy()
            # A rejected trial has a penalty gradient, not a CV derivative.
            last_pg = residual(self.last, g, self.bounds) if np.isfinite(self.mae) else None
            if np.array_equal(self.last, start):
                start_pg = last_pg
            if self.refinement in ("r1a", "r1b"):
                g[k:] -= g[k:].mean()
            return diagonal*g if scaled else g

        result = None
        try:
            result = minimize(objective, np.zeros_like(point) if scaled else point,
                              jac=gradient, method="SLSQP", bounds=bounds,
                              constraints=constraint, options={"ftol": 1e-9, "maxiter": self.limit})
        except Limit:
            pass
        end = self.trial_point(physical(result.x)) if result is not None else None
        end_pg = last_pg if end is not None and np.array_equal(end, last_jac_x) else None
        success = result is not None and bool(result.success)
        reason = str(result.message) if result is not None else "evaluation_limit"
        self.search.event(
            'g4_slsqp_end', branch=self.branch, cycle=self.cycle, reason=reason,
            success=success, status=int(result.status) if result is not None else None,
            iterations=int(result.nit) if result is not None else None,
            evaluations=self.evals-evals, gradients=self.grads-grads,
            tried_new_point=moved, step_inf=float(np.max(np.abs(end-start))) if end is not None else None,
            start_mae=start_mae, best_mae=self.best_mae,
            start_projected_inf=start_pg, end_projected_inf=end_pg,
            success_high_residual=success and end_pg is not None and end_pg > PG_TOL,
            success_no_step=success and not moved)
        if result is None:
            raise Limit
        return reason

    def recover(self, reason):
        """R2 checks the best exact-CV point, even if SciPy returned a worse iterate."""
        for attempt in (1, 2):
            if self.evals >= self.limit or not np.isfinite(self.best_mae):
                break
            self.method = "recovery"
            start, before = self.best_x.copy(), self.best_mae
            grad = self.jac(start)
            initial = self.loss
            direction = project(start-grad, self.bounds)-start
            pg = float(np.max(np.abs(direction)))
            accepted = None
            probes = 0
            if pg > PG_TOL:
                for i in range(12):
                    if self.evals >= self.limit:
                        break
                    fraction = .2**i
                    loss = self.value(start + fraction*direction)
                    probes += 1
                    if self.mae < before and loss < initial:
                        accepted = fraction
                        break
            self.search.event("g4_recovery", branch=self.branch, cycle=self.cycle, attempt=attempt,
                              reason=reason, projected_inf=pg, probes=probes, fraction=accepted,
                              initial_mae=before, best_mae=self.best_mae)
            self.method = "slsqp"
            if accepted is None or self.evals >= self.limit:
                break
            reason = self.slsqp(self.last.copy())
        return reason

    def lbfgsb(self, point):
        self.method = 'lbfgsb'
        k = len(self.bounds)
        result = minimize(normalized_objective, point, args=(k, self.value, self.jac),
                          method='L-BFGS-B', jac=True,
                          bounds=[*self.bounds, *([(0., 1.)]*(len(point)-k))],
                          options=dict(ftol=1e-12, gtol=1e-6, maxiter=self.limit, maxls=30))
        return str(result.message)

    def expansion_step(self, start, proposal, steps, *, multiplier=1., group=None):
        """Probe the feasible Adam segment using only the warm-up allowance."""
        initial = self.best_mae
        attempts = []
        accepted = None
        for power in range(11):
            if self.evals >= steps:
                break
            fraction = 10. ** -power
            trial = proposal if power == 0 else start + fraction * (proposal - start)
            previous = self.best_mae
            self.value(trial)
            attempts.append(dict(fraction=fraction, evaluation=self.evals,
                                 mae=float(self.mae) if np.isfinite(self.mae) else None))
            if self.best_mae < previous:
                accepted = fraction
                if power == 0:
                    break
            elif accepted is not None:
                break
        self.search.event('g4_expansion_step', branch=self.branch, cycle=self.cycle,
                          initial_mae=initial, attempts=attempts, accepted_fraction=accepted,
                          rate_multiplier=multiplier, best_mae=self.best_mae,
                          **({"group": group} if group else {}))
        self.accepted_fraction = accepted
        return self.best_x.copy() if accepted is not None else None

    def directional(self, point, screen):
        """Search the segment to a mixture of admitted terms, reusing the screen derivative."""
        slopes = np.asarray(screen['admitted_slopes'], dtype=float)
        self.best_mae = -self.search.best.best_score_
        if not len(slopes):
            return
        mix = slopes / slopes.sum()
        slope = float(mix @ slopes)
        n = len(self.blocks)
        direction = -point[-n:].copy()
        direction[-len(mix):] += mix
        self.method = 'directional'
        t, accepted = .1, 0.
        probes = []
        for _ in range(min(10, self.limit - 1)):
            x = point.copy()
            x[-n:] += t * direction
            if self.search.clock.limits.prune_trial_weights is True:
                x = self.trial_point(x)
            mae, loss = self.search.trial(self.cache, self.blocks, x, self.branch,
                                          self.cycle, self.method)
            self.evals += 1
            probes.append(dict(fraction=t, mae=float(mae) if np.isfinite(mae) else None))
            if mae < self.best_mae:
                self.best_x, self.best_mae, accepted = x, mae, t
            elif accepted:
                break
            # Quadratic through zero and t, with the smooth derivative at zero.
            # Contract faster if the model badly overpredicts the gain.
            predicted = -slope * t
            gain = screen['smooth_loss'] - loss
            if predicted <= 0 or (gain >= predicted and accepted):
                break
            ratio = .5 / (1. - gain / predicted) if gain < predicted else .1
            if not accepted and ratio > .4:
                ratio = .1
            t *= float(np.clip(ratio, .05, .8))
        self.search.event('g4_directional', branch=self.branch, cycle=self.cycle,
                          mixture=mix.tolist(), slope=slope, attempts=probes,
                          accepted_fraction=accepted, best_mae=self.best_mae)

    def grouped_adam(self, point, steps):
        """H20 expansion only. Each group owns its rate, moments and bias clock."""
        k, n = len(self.bounds), len(self.blocks)
        groups = {"weights": slice(k, None)}
        adaptive = self.strategy == "group_adaptive"
        calibrate_once = self.strategy in ("decoupled", "decoupled_powers", "decoupled_groups")
        if adaptive or self.strategy == "decoupled_groups":
            groups.update(alpha=slice(0, 1), gammas=slice(1, n+1))
        elif self.strategy == "decoupled_powers":
            groups["continuous"] = slice(0, n+1)
        else:
            groups["continuous"] = slice(0, k)
        if k > n+1 and self.strategy in ("group_adaptive", "decoupled_powers", "decoupled_groups"):
            groups["powers"] = slice(n+1, k)
        rates = dict.fromkeys(groups, 1.)
        ticks = dict.fromkeys(groups, 0)
        m, v = np.zeros_like(point), np.zeros_like(point)
        x = point.copy()
        for turn in range(steps):
            if self.evals >= steps:
                break
            joint = calibrate_once and turn >= len(groups)
            name = list(groups)[turn % len(groups)]
            if not joint and not rates[name]:
                continue
            # At the warm-up limit only the score can affect the handoff.
            # SLSQP can still request this point's cached adjoints.
            if self.evals + 1 == steps and self.refinement != 'r1b':
                self.value(x)
                if self.evals >= steps:
                    break
            grad = self.jac(x)
            if self.evals >= steps:
                break
            if residual(x, grad, self.bounds) <= PG_TOL:
                return "projected_gradient"
            proposal = x.copy()
            decay = .1 + .9*(1.+np.cos(np.pi*turn/steps))/2.
            for group, idx in groups.items():
                if (not joint and name != group) or not rates[group]:
                    continue
                weights = group == "weights"
                g = grad[idx]
                if weights:
                    g = g - g.mean()
                ticks[group] += 1
                t = ticks[group]
                m[idx] = .9*m[idx] + .1*g
                v[idx] = .999*v[idx] + .001*g**2
                lr = (.025 if weights else .12) * rates[group] * decay
                step = lr / (np.sqrt(v[idx]/(1.-.999**t)) + 1e-8)
                proposal[idx] -= step*m[idx]/(1.-.9**t)
                if weights:
                    proposal[idx] = diagonal_simplex(proposal[idx], step)
                else:
                    proposal[idx] = np.clip(proposal[idx], *self.bounds[idx].T)
            if joint:
                x = proposal
                continue
            # Probes may finish on a rejected point. Resume at the best accepted
            # point and charge any gradient re-evaluation to this same allowance.
            accepted = self.expansion_step(x, proposal, steps, multiplier=rates[name], group=name)
            if accepted is None:
                rates[name] = 0.
            else:
                x = accepted
                rates[name] *= self.accepted_fraction
                if adaptive and self.accepted_fraction == 1.:
                    rates[name] = min(1., 1.5*rates[name])
            if not any(rates.values()):
                return "expansion_no_gain"
        return "step_limit"

    def adam(self, point, steps, *, safeguard=False):
        self.method = 'adam'
        if self.strategy in ("decoupled", "alternating", "group_adaptive",
                             "decoupled_powers", "decoupled_groups"):
            return self.grouped_adam(point, steps)
        k = len(self.bounds)
        x = point.copy()
        m, v = np.zeros_like(x), np.zeros_like(x)
        weight_lr = .000025 if self.strategy == 'small_lr' else .025
        rates = np.r_[np.full(k, .12), np.full(len(x)-k, weight_lr)]
        multiplier = 1.
        calibrate = self.strategy in ('calibrated', 'adaptive')
        for t in range(1, steps+1):
            if (safeguard or calibrate) and self.evals >= steps:
                break
            if t == steps and self.refinement != 'r1b' and not (safeguard or calibrate):
                self.value(x)
                break
            grad = self.jac(x)
            if residual(x, grad, self.bounds) <= PG_TOL:
                return 'projected_gradient'
            # Remove the common normal component before estimating the moments.
            grad[k:] -= grad[k:].mean()
            m = .9*m + .1*grad
            v = .999*v + .001*grad**2
            decay = .1 + .9*(1.+np.cos(np.pi*(t-1)/steps))/2.
            step = rates*multiplier*decay/(np.sqrt(v/(1.-.999**t)) + 1e-8)
            start = x.copy()
            x -= step*m/(1.-.9**t)
            x[:k] = np.clip(x[:k], *self.bounds.T)
            x[k:] = diagonal_simplex(x[k:], step[k:])
            backtrack = ((safeguard or calibrate) and t == 1) or self.strategy == 'adaptive'
            if backtrack and self.evals < steps:
                x = self.expansion_step(start, x, steps, multiplier=multiplier)
                if x is None:
                    return 'expansion_no_gain'
                if calibrate:
                    multiplier *= self.accepted_fraction
                    if self.strategy == 'adaptive' and self.accepted_fraction == 1.:
                        multiplier = min(1., multiplier * 1.5)
        return 'step_limit'

    def run(self, point, *, rescue=False, safeguard=False, strategy=None, screen=None):
        arm = self.search.clock.arm
        self.strategy = strategy if self.cycle else None
        try:
            if arm == 'g4a':
                reason = self.adam(point, self.limit)
            elif arm == 'g4l':
                reason = self.lbfgsb(point)
            else:
                if self.strategy in ('direct', 'directional'):
                    if self.strategy == 'directional':
                        self.directional(point, screen)
                        point = self.best_x
                        self.method = 'slsqp'
                elif arm in ('g4h', 'g4h20') or rescue:
                    steps = max(1, self.limit//5) if arm == 'g4h20' else self.limit//2
                    warmup = self.adam(point, steps, safeguard=safeguard)
                    self.search.event('g4_switch', branch=self.branch, cycle=self.cycle,
                                      reason=warmup, evaluations=self.evals, best_mae=self.best_mae,
                                      adam_steps=steps, rescue=rescue)
                    point = self.best_x
                    self.method = 'slsqp'
                reason = self.slsqp(point)
                if self.refinement == "r2":
                    reason = self.recover(reason)
        except Limit:
            reason = 'evaluation_limit'
        self.search.event('g4_local_end', branch=self.branch, cycle=self.cycle,
                          method=self.method, reason=reason, evaluations=self.evals,
                          gradients=self.grads, best_mae=self.best_mae)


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
                except FoldCholeskyError as exc:
                    raise FoldCholeskyError(i, str(exc)) from exc
                del exact
        errors, losses, gradients = zip(*results)
        gradient = np.mean(gradients, axis=0)
        if deferred:
            vectors.exact_gradient = gradient
        self.event("g4_fp64_recovered", method=method, fold=failed_fold, retry=self.retries, mae=float(np.mean(errors)))
        return np.concatenate(errors), float(np.mean(losses)), gradient

    def trial(self, cache, blocks, x, branch, cycle, method, vectors=None):
        cache = at_point(cache, x)
        n = len(blocks)
        params = dict(alpha=float(np.exp(x[0])), gammas=np.exp(x[1:n+1]).tolist(),
                      kernel_weights=x[-n:].tolist(), kernel_types=list(cache.kernel_types),
                      kernel_blocks=[self.source_blocks[i] for i in blocks])
        try:
            errors, loss, _ = self.score(cache, blocks, x, vectors, deferred=vectors is not None, method=method)
        except FoldCholeskyError as exc:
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
        score = -float(errors.mean())
        history = self.best.cv_results_
        history['params'].append(full)
        history['mean_test_score'].append(score)
        history['std_test_score'].append(float(errors.std()))
        if self.refinement == 'r3' and cycle <= 2:
            if branch not in self.branches or score > self.branches[branch][0]:
                self.branches[branch] = (score, full)
        if score > self.best.best_score_:
            self.best.best_score_, self.best.best_params_, self.best.best_split_scores_ = score, full, -errors
            self.lead = int(branch)
        if counts['elapsed_seconds'] - self.last_progress >= 60:
            self.progress("%s, cycle %d", method, cycle)
        return -score, loss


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
    from composite_krr.cv_memory import mark
    for cycle in (1, 2):
        before = -search.best.best_score_
        for branch in branches:
            score, incumbent = search.branches[branch]
            search.event("g4_beam_branch", cycle=cycle, branch=branch, initial_mae=-score)
            mix, blocks, point, diag = screen(incumbent, cycle)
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
    from composite_krr.cv_memory import balance_validation, mark
    balance_validation((cache, i) for i in blocks)
    logger.info("%s | 96 Sobol candidates | %d starts | up to %d cycles",
                clock.arm.upper(), budget.starts, budget.cycles)
    mark("sobol")
    scores = [search.trial(cache, blocks, x, i, 0, 'sobol')[0] for i, x in enumerate(points)]
    mark("initial_refinement")
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) < budget.starts:
        raise FloatingPointError("Too few valid Sobol candidates for the requested starts.")
    selected = [int(valid[i]) for i in _starts(points[valid], np.asarray(scores)[valid], span)[:budget.starts]]
    search.event('g4_starts', selected=selected)
    search.progress('Sobol complete')
    for i in selected:
        Local(search, cache, blocks, points[i], int(i), 0, budget.initial_evaluations).run(points[i])

    search.progress('initial refinement')
    extras, gains = {}, []

    def screen(screened, cycle, *, diagnostic=False):
        mark(f"screen_{cycle}")
        diag = {}
        profile = getattr(clock, 'profile', None)
        with profile.phase('screen_inclusive') if profile else nullcontext():
            mix, blocks, x = expand(cache, extras, screened, prefix, legal,
                                    build_alternate, lambda: False, journal, cycle, search.smoothing,
                                    diagnostics=diag, profile=profile, strategy=strategy, source_blocks=source_blocks,
                                    centers=gamma_centers,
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
            mix, blocks, x, diag = screen(screened, cycle, diagnostic=diagnostic)
            bounds = search.bounds(diag['blocks'])
            if diag.get("n_powers"):
                bounds = np.vstack((bounds, [[1., 2.]] * diag["n_powers"]))
            pg = residual(diag['point'], diag['gradient']/scale, bounds)
            slope = None if diag['min_slope'] is None else diag['min_slope']/scale
        passed = converged(pg, slope, gains)
        search.event('g4_check', cycle=cycle, projected_inf=pg, min_relative_slope=slope,
                     gains=gains, converged=passed, reused_screen=reuse, capacity=diag['capacity'], added=diag['added'])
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
    if enabled("fp64_finish"):
        # The terminal stage needs only the live mixture and fold target metadata.
        from g3 import prune_mixture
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
    search.event('g4_end', reason=reason, gains=gains)
    search.progress('stop %s (%d rejected)', reason, search.rejected)
    search.stage.finish(stop_reason=reason)
    attach_random_search_history(search.best, scoring='neg_mean_absolute_error')
    return search.best
