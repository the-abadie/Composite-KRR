"""Local SLSQP, L-BFGS-B and Adam updates for a single branch."""
from contextlib import nullcontext

import numpy as np
from scipy.optimize import minimize

from composite_krr.backends.torch_runtime import require_torch
from composite_krr.kernels.metrics import at_point, powers
from composite_krr.search.kite.convergence import (
    PG_TOL,
    diagonal_simplex,
    normalized_objective,
    project,
    residual,
)
from composite_krr.search.kite.gradients import _contract
from composite_krr.search.kite.screening import PRUNE_WEIGHT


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
