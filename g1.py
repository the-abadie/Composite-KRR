"""Time-matched multistart optimization of additive exact KRR."""
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from composite_krr.packed_distances import PackedDistances
from composite_krr.torch_runtime import require_torch
from postprocess import attach_random_search_history
from pytorch_backend import composite_kernel_from_distances_pytorch, _inverse_transform_tensor_pytorch
from target_readout import ReadoutInverse
from kernels import radial_torch
from kernel_family import search_block
from composite_krr.bandwidth import _gamma_centers_from_distance_cache


class SearchClock:
    """Measure synchronized search wall time on one allocated device."""

    def __init__(self, spec):
        self.arm = spec.search.paired_optimizer
        protocol = spec.model_dump(mode="json", exclude={"output", "run_name"})
        protocol["search"].pop("paired_optimizer")
        self.identity = dict(protocol_sha256=sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
                             job=os.getenv("SLURM_JOB_ID"), host=socket.gethostname(),
                             visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
        output = Path(spec.output.directory)
        if output.parent.name != self.arm:
            raise ValueError("Expected output .../{control,g1,g1_adaptive,g2}/<replicate> for paired search.")
        self.budget = None
        if self.arm != "control":
            path = output.parent.parent / "control" / output.name / "search_summary.json"
            summary = json.loads(path.read_text())
            record = summary["settings"]["search_timing"]
            if (summary["status"] != "complete" or record["arm"] != "control"
                    or record["identity"] != self.identity or not np.isfinite(record["seconds"])
                    or record["seconds"] <= 0):
                raise ValueError("Missing or incompatible paired control timing.")
            self.budget = record["seconds"]

    def start(self, cache):
        torch = require_torch()
        self.device = cache.folds[0].y_train_transformed.device
        if any(f.y_train_transformed.device != self.device for f in cache.folds):
            raise ValueError("Paired optimization requires a single device.")
        self.sync = lambda: torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None
        self.sync()
        self.started = perf_counter()

    def finish(self, journal):
        self.sync()
        journal.settings["search_timing"] = dict(arm=self.arm, identity=self.identity,
            seconds=perf_counter() - self.started, budget_seconds=self.budget)


def _log_derivative(term, data, scale, family):
    """Overwrite a radial kernel with its derivative w.r.t. log gamma."""
    if family == "rational_quadratic":
        return term.square_().mul_(data).mul_(-scale)
    # t² = 6γD or 10γD. Reuse the term buffer and bound temporary memory
    # in the same way as radial_torch, including its underflow cutoff.
    is32 = family == "matern32"
    term.copy_(data).mul_(scale).clamp_max_(640000).mul_(6 if is32 else 10).sqrt_()
    for t in term.view(-1).split(2**23):
        factor = t.square()
        if not is32:
            factor.mul_(t + 1)
        t.neg_().exp_().mul_(factor).mul_(-.5 if is32 else -1/6)
        del factor
    return term


def _contract(distances, left, right, gamma, weights, families):
    """Contract left @ (dK/dtheta) @ right without storing a derivative bank."""
    torch = require_torch()
    layouts = {}
    dw, dg = [], []
    for d, scale, weight, family in zip(distances, gamma, weights, families, strict=True):
        if isinstance(d, PackedDistances):
            if d.panel_size not in layouts:
                outer = torch.empty_like(d.values)
                for start, stop, panel in d.panel_views(outer):
                    torch.mul(left[start:stop, None], right[None, :stop], out=panel)
                    if start:
                        panel[:, :start].addcmul_(right[start:stop, None], left[None, :start])
                layouts[d.panel_size] = outer
            data, contraction = d.values, layouts[d.panel_size]
        else:
            if None not in layouts:
                layouts[None] = torch.outer(left, right).flatten()
            data, contraction = d.reshape(-1), layouts[None]
        term = radial_torch(data, scale, family)
        dw.append(contraction.dot(term))
        if family in ("rbf", "laplacian"):
            dg.append(-weight * scale * contraction.dot(term.mul_(data)))
        else:
            dg.append(weight * contraction.dot(_log_derivative(term, data, scale, family)))
        del term
    return torch.cat((torch.stack(dg), torch.stack(dw)))


def _fold_scale(fold):
    transformer = fold.target_transformer
    sd = transformer.training_sd if isinstance(transformer, ReadoutInverse) else transformer.scale_
    return float(sd[0]) or 1.


def _inverse_and_slope(transformer, values):
    """Recover total energy and dE/dz from standardized per-atom residual z."""
    if not isinstance(transformer, ReadoutInverse):
        sd = float(transformer.scale_[0])
        return values * sd + float(transformer.mean_[0]), sd
    torch = require_torch()
    power = transformer.transformer
    residual = _inverse_transform_tensor_pytorch(power, values[:, None]).flatten()
    n = torch.as_tensor(transformer.scale, device=values.device, dtype=values.dtype).flatten()
    reference = torch.as_tensor(transformer.baseline, device=values.device, dtype=values.dtype).flatten()
    # Reciprocal derivative of the forward Yeo–Johnson map, including λ=0 and 2.
    exponent = (1. - float(power.lambdas_[0])) * residual.sign()
    slope = (1. + residual.abs()).pow(exponent) * float(power._scaler.scale_[0]) * n
    return residual * n + reference, slope


def evaluate(cache, x, gradient=True, epsilons=None):
    """Coordinates are log(alpha), log(gammas), then simplex weights."""
    torch = require_torch()
    with torch.no_grad():
        n = cache.n_components
        params = cache.folds[0].y_train_transformed.new_tensor(x)
        alpha, gamma, weights = params[0].exp(), params[1:n+1].exp(), params[n+1:]
        opts = dict(gammas=gamma, weights=weights, kernel_types=cache.kernel_types)
        rows = []
        for i, fold in enumerate(cache.folds):
            train = composite_kernel_from_distances_pytorch(fold.train_distances, **opts)
            train.diagonal().add_(alpha)
            factor = torch.linalg.cholesky(train)
            del train
            c = torch.cholesky_solve(fold.y_train_transformed.reshape(-1, 1), factor).flatten()
            val = composite_kernel_from_distances_pytorch(fold.validation_train_distances, **opts)
            prediction, slope = _inverse_and_slope(fold.target_transformer, val @ c)
            error = prediction - fold.y_validation_torch.flatten()
            eps = 1e-4 * _fold_scale(fold) if epsilons is None else epsilons[i]
            radius = (error.square() + eps**2).sqrt()
            row = torch.stack((error.abs().mean(), radius.mean() - eps))
            if gradient:
                g = (slope / error.numel()) * error / radius
                # Reuse the primal factor for the adjoint, independent of parameter count.
                v = torch.cholesky_solve((val.T @ g)[:, None], factor).flatten()
            del factor, val
            if gradient:
                deriv = _contract(fold.validation_train_distances, g, c, gamma, weights, cache.kernel_types)
                deriv -= _contract(fold.train_distances, v, c, gamma, weights, cache.kernel_types)
                row = torch.cat((row, (-alpha * v.dot(c)).reshape(1), deriv))
            rows.append(row)
        values = torch.stack(rows).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite G1 CV result.")
    return values[:, 0], values[:, 1].mean(), values[:, 2:].mean(axis=0)


def _starts(points, scores, span):
    pool = list(np.argsort(scores)[:max(8, len(points)//3)])
    selected = [pool.pop(0)]
    while pool and len(selected) < 8:
        delta = (points[pool, None] - points[selected]) / span
        selected.append(pool.pop(np.square(delta).sum(axis=2).min(axis=1).argmax()))
    return selected


class _Deadline(Exception):
    pass


def optimize(cache, alpha_bounds, prior, legal, seed, prefix, journal, clock, *, build_alternate=None):
    n = cache.n_components
    deadline = clock.started + clock.budget
    lo, hi = np.log([alpha_bounds, *prior]).T
    bounds = [*np.log([alpha_bounds, *legal]), *([(0., 1.)] * n)]
    sobol = qmc.Sobol(2*n+1, scramble=True, seed=seed).random_base2(7)[:96]
    weights = -np.log(np.maximum(sobol[:, n+1:], 1e-15))
    weights[::4] = 1.
    points = np.column_stack((lo + (hi-lo)*sobol[:, :n+1], weights / weights.sum(1)[:, None]))
    name = "G2" if clock.arm == "g2" else "G1"
    stage = journal.stage(name, requested_trials=None, bounds=dict(log_and_simplex=bounds,
                          sobol_gamma_prior=prior, seconds=clock.budget))
    history = dict(params=[], mean_test_score=[], std_test_score=[])
    best = SimpleNamespace(stage_name=name, best_score_=-np.inf, cv_results_=history)

    scales = np.array([_fold_scale(fold) for fold in cache.folds])
    epsilons = 1e-4 * scales

    def trial(x, branch, rung, *, alternate=None, block=None):
        current = cache if alternate is None else alternate
        errors, loss, grad = evaluate(current, x, gradient=rung > 0, epsilons=epsilons)
        params = dict(alpha=float(np.exp(x[0])), gammas=np.exp(x[1:n+1]).tolist(),
                      kernel_weights=x[n+1:].tolist())
        if name == "G2":
            params["kernel_types"] = list(current.kernel_types)
        score = -float(errors.mean())
        stage.trial(params, -errors, branch=int(branch), rung=rung, smooth_loss=loss,
                    **({"family_block": block} if block is not None else {}),
                    elapsed_seconds=perf_counter()-clock.started)
        full = {prefix+k: v for k, v in params.items()}
        history["params"].append(full)
        history["mean_test_score"].append(score)
        history["std_test_score"].append(float(errors.std()))
        if score > best.best_score_:
            best.best_score_, best.best_params_, best.best_split_scores_ = score, full, -errors
        return -score, loss, grad

    scores = []
    for i, x in enumerate(points):
        if scores and perf_counter() >= deadline:
            break
        scores.append(trial(x, i, 0)[0])
    # Freeze the smoothing scale before refinement so line searches optimize
    # one fixed objective. Only inner-CV residuals from the Sobol screen enter.
    if clock.arm == "g1_adaptive":
        epsilons = np.clip(-.01 * best.best_split_scores_, 1e-12 * scales, 1e-6 * scales)
    journal.append(dict(event="g1_smoothing", arm=clock.arm, fold_training_sd=scales,
                        screen_fold_mae=-best.best_split_scores_, refinement_epsilon=epsilons))
    selected = _starts(points, scores, np.r_[hi-lo, np.ones(n)])
    if name == "G2" and perf_counter() < deadline:
        # Greedy early sweep at the best screen point. The same selected
        # families apply to all starts, so no per-branch distance banks survive.
        options = ("rbf", "laplacian", "matern32", "matern52", "rational_quadratic")
        lead = selected[0]
        params = best.best_params_.copy()
        score = best.best_score_
        centers = _gamma_centers_from_distance_cache(cache, legal)

        def fit_family(block, candidate_cache, candidates):
            winner = SimpleNamespace(best_score_=-np.inf)
            for candidate in candidates:
                if perf_counter() >= deadline:
                    raise _Deadline
                values = {k: v[0] for k, v in candidate.items()}
                x = points[lead].copy()
                x[1:n+1] = np.log(values[prefix + "gammas"])
                mae, _, _ = trial(x, lead, -1, alternate=candidate_cache, block=block)
                if -mae > winner.best_score_:
                    winner = SimpleNamespace(best_score_=-mae, best_params_=values)
            return winner

        completed = 0
        try:
            for i in range(n):
                if perf_counter() >= deadline:
                    raise _Deadline
                cache, params, score, _ = search_block(
                    cache, i, params, score, legal[i], centers[i], options, prefix=prefix,
                    fit=fit_family, build=build_alternate, adaptive=True)
                completed += 1
        except _Deadline:
            # A candidate from an interrupted block can still win the final refit.
            pass
        journal.append(dict(event="kernel_family_selected", kernel_types=cache.kernel_types,
                            completed_blocks=completed, score=score))
        if perf_counter() < deadline:
            # Transfer bandwidths by the distance median. Only the winning
            # screen point already has a valid score under the new assignment.
            new_centers = _gamma_centers_from_distance_cache(cache, legal)
            points[:, 1:n+1] += np.log(np.divide(new_centers, centers))
            points[:, 1:n+1] = np.clip(points[:, 1:n+1], *np.log(legal).T)
            points[lead, 1:n+1] = np.log(params[prefix + "gammas"])
            for i in selected[1:]:
                scores[i] = np.inf
            scores[lead] = -score
    branches = [(scores[i], i, points[i]) for i in selected]
    reserve = iter(i for i in np.argsort(scores) if i not in selected)
    jac = np.r_[np.zeros(n+1), np.ones(n)]
    constraint = dict(type="eq", fun=lambda x: x[n+1:].sum()-1, jac=lambda x: jac)
    # Allocate refinement time in proportion to 8x8, 4x12, 2x20, 1x30 steps.
    shares = [64, 48, 40, 30]
    scale = max(min(scores), 1e-15)
    for rung, share in enumerate(shares, 1):
        now = perf_counter()
        end = now + (deadline-now)*share/sum(shares[rung-1:])
        survivors = []
        for j, (error, branch, point) in enumerate(branches):
            now = perf_counter()
            cutoff = now + (end-now)/(len(branches)-j)
            incumbent = (error, branch, point)

            def objective(x):
                nonlocal incumbent
                if perf_counter() >= cutoff:
                    raise _Deadline
                # SLSQP may leave the equality plane by roundoff during line search.
                x = x.copy()
                w = x[n+1:]
                w[w < 1e-14] = 0
                total = w.sum()
                if total == 0:
                    return 1e20, -jac
                w /= total
                mae, loss, grad = trial(x, branch, rung)
                if mae < incumbent[0]:
                    incumbent = (mae, branch, x)
                dw = grad[n+1:]
                dw[:] = (dw - dw @ w) / total
                return loss/scale, grad/scale

            while perf_counter() < cutoff:
                try:
                    result = minimize(objective, point, jac=True, method="SLSQP", bounds=bounds,
                                      constraints=constraint, options={"ftol": 1e-10, "maxiter": 200})
                except _Deadline:
                    break
                journal.append(dict(event="g1_stop", rung=rung, branch=int(branch),
                                    status=int(result.status), iterations=int(result.nit)))
                if rung != 4:
                    break
                branch = next(reserve, None)
                if branch is None:
                    break
                point = points[branch]
            survivors.append(incumbent)
        branches = sorted(survivors, key=lambda b: b[0])[:max(1, len(survivors)//2)]
    stage.finish(stop_reason="time_budget" if perf_counter() >= deadline else "starts_exhausted")
    attach_random_search_history(best, scoring="neg_mean_absolute_error")
    return best
