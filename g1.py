"""Time-matched multistart optimization of additive exact KRR."""
from hashlib import sha256
from contextlib import nullcontext
import json
import os
from pathlib import Path
import socket
from time import perf_counter
from types import SimpleNamespace

from composite_krr.kernels.metrics import at_point, decode
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from composite_krr.backends.packed_distances import PackedDistances
from composite_krr.cv.memory import compute_matrix, enabled, slabs
from composite_krr.search.profile import SearchProfile
from composite_krr.backends.torch_runtime import require_torch
from composite_krr.reporting.history import attach_random_search_history
from composite_krr.backends.torch_prediction import composite_kernel_from_distances_pytorch
from composite_krr.backends.torch_transforms import _inverse_transform_tensor_pytorch
from composite_krr.data.readout import ReadoutInverse
from composite_krr.kernels.functions import radial_torch
from composite_krr.kernels.families import restore_block, search_block
from composite_krr.kernels.bandwidth import _gamma_centers_from_distance_cache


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
            raise ValueError("Expected output .../<optimizer>/<replicate> for paired search.")
        self.budget = None
        self.profile = None
        self.profile_enabled = spec.reporting.search_profile
        if self.arm.startswith("g4"):
            self.limits = spec.search.g4_budget
            self.wasserstein_channels = {i: self.limits.wasserstein_channels[d.id]
                                         for i, d in enumerate(spec.descriptors)
                                         if d.id in self.limits.wasserstein_channels}
        elif self.arm != "control":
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
        if self.profile_enabled:
            self.profile = SearchProfile(self.device)
        self.sync()
        self.started = perf_counter()

    def finish(self, journal):
        self.sync()
        journal.settings["search_timing"] = dict(arm=self.arm, identity=self.identity,
            seconds=perf_counter() - self.started, budget_seconds=self.budget)
        if self.profile is not None:
            journal.settings["search_timing"]["profile"] = self.profile.summary()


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


def _contract(distances, left, right, gamma, weights, families, *, weights_only=False, zero=None):
    # Contract one panel at a time. Distinct terms may alias the same geometry.
    first = distances[0]
    if not enabled("tiled") and not enabled("float32_storage") and not (enabled("stream_validation") and not isinstance(first, PackedDistances)
                                     and first.device != left.device):
        return _contract_block(distances, left, right, gamma, weights, families,
                               weights_only=weights_only, zero=zero)
    torch = require_torch()
    dg, dp, dw = [], [], []
    for j, (d, scale, weight, family) in enumerate(zip(distances, gamma, weights, families, strict=True)):
        def tiles():
            if isinstance(d, PackedDistances):
                for a, b, panel in d.panel_views(d.values):
                    outer = torch.outer(left[a:b], right[:b])
                    if a:
                        outer[:, :a].addcmul_(right[a:b, None], left[None, :a])
                    yield panel, outer
            else:
                for a, tile in slabs(d, left.device):
                    yield tile, torch.outer(left[a:a+len(tile)], right)
        total = None
        for data, outer in tiles():
            value = _contract_block([data.to(dtype=left.dtype)], left, right, [scale], [weight], [family],
                                    weights_only=weights_only, zero=None if zero is None else [zero[j]],
                                    outer_tile=outer)
            total = value if total is None else total + value
            del data, outer
        dw.append(total[-1])
        if not weights_only:
            dg.append(total[0])
            if len(total) == 3:
                dp.append(total[1])
    return torch.stack(dg + dp + dw)


def _contract_block(distances, left, right, gamma, weights, families, *, weights_only=False,
                    zero=None, outer_tile=None):
    """Contract left @ (dK/dtheta) @ right without storing a derivative bank."""
    torch = require_torch()
    layouts = {} if outer_tile is None else {None: outer_tile.flatten()}
    dw, dg, dp = [], [], []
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
            data, contraction = compute_matrix(d, left.device).reshape(-1), layouts[None]
        term = radial_torch(data, scale, family)
        dw.append(contraction.dot(term))
        if weights_only:
            del term, data
            continue
        _, radial, power = decode(family)
        if zero is not None and zero[len(dg)]:
            # dw is still required to let a zero-weight term re-enter.
            dg.append(torch.zeros_like(dw[-1]))
            if power is not None:
                dp.append(torch.zeros_like(dw[-1]))
        elif radial == "rbf":
            dg.append(-weight * scale * contraction.dot(term.mul_(data)))
        elif radial in ("power", "exponential"):
            # dK/dp = (dK/dlog gamma) log(D)/2, with zero limit at D=0.
            # Bound scratch space even when a packed fold has millions of pairs.
            exponent = .5 if power is None else power/2
            for buf, dist in zip(term.split(2**22), data.split(2**22)):
                buf.mul_(dist.pow(exponent))
            dg.append(-weight * scale * contraction.dot(term))
            if power is not None:
                for buf, dist in zip(term.split(2**22), data.split(2**22)):
                    buf.mul_(dist.clamp_min(torch.finfo(dist.dtype).tiny).log_())
                dp.append(-.5 * weight * scale * contraction.dot(term))
        else:
            dg.append(weight * contraction.dot(_log_derivative(term, data, scale, radial)))
        del term, data
    if weights_only:
        return torch.stack(dw)
    return torch.stack(dg + dp + dw)


def _fold_scale(fold):
    transformer = fold.target_transformer
    if isinstance(transformer, ReadoutInverse):
        sd = transformer.training_sd
    elif hasattr(transformer, "training_sd_"):
        sd = transformer.training_sd_
    else:
        sd = transformer.scale_
    return float(sd[0]) or 1.


def _inverse_and_slope(transformer, values):
    """Return original-unit predictions and their derivatives w.r.t. model outputs."""
    if isinstance(transformer, ReadoutInverse):
        residual, slope = _inverse_and_slope(transformer.transformer, values)
        torch = require_torch()
        n = torch.as_tensor(transformer.scale, dtype=values.dtype, device=values.device).flatten()
        reference = torch.as_tensor(transformer.baseline, dtype=values.dtype, device=values.device).flatten()
        return residual * n + reference, slope * n
    if hasattr(transformer, "named_steps") and "log" in transformer.named_steps:
        scaler = transformer.named_steps["scaler"]
        log_y, sd = _inverse_and_slope(scaler, values)
        y = log_y.exp()
        return y, y * sd
    if hasattr(transformer, "lambdas_"):
        y = _inverse_transform_tensor_pytorch(transformer, values[:, None]).flatten()
        # Reciprocal derivative of the forward Yeo–Johnson map, including λ=0 and 2.
        exponent = (1. - float(transformer.lambdas_[0])) * y.sign()
        slope = (1. + y.abs()).pow(exponent) * float(transformer._scaler.scale_[0])
        if getattr(transformer, "smooth_inverse", False):
            edge = values.clamp(float(transformer.z_min_[0]), float(transformer.z_max_[0]))
            slope = slope * (1. - (values - edge).tanh().square())
        return y, slope
    sd = float(transformer.scale_[0])
    return values * sd + float(transformer.mean_[0]), sd


class FoldCholeskyError(ArithmeticError):
    """A specific CV candidate failed to factor on one training fold."""
    def __init__(self, fold, message):
        super().__init__(message)
        self.fold = fold


def _promoted_kernel(distances, gammas, weights, kernel_types):
    """Promote only the current tile, including before fractional powers."""
    first = distances[0]
    packed = isinstance(first, PackedDistances) and all(
        isinstance(d, PackedDistances) and d.panel_size == first.panel_size for d in distances)
    out = gammas.new_empty(first.values.shape if packed else first.shape)
    for j, distance in enumerate(distances):
        if packed:
            matrix = distance.values
        else:
            matrix = distance.dense() if isinstance(distance, PackedDistances) else distance
        for start, tile in slabs(matrix.reshape(-1, 1), gammas.device):
            target = out.view(-1)[start:start+len(tile)]
            term = radial_torch(tile.flatten().to(dtype=gammas.dtype), gammas[j], kernel_types[j])
            if j == 0:
                target.copy_(term.mul_(weights[j]))
            else:
                target.addcmul_(term, weights[j])
            del term
    return first.unpack(out) if packed else out


def evaluate(cache, x, gradient=True, epsilons=None, adjoints=None, *, defer_gradient=False, profile=None):
    """Coordinates are log(alpha), log(gammas), then simplex weights."""
    torch = require_torch()
    with torch.no_grad():
        n = cache.n_components
        cache = at_point(cache, x)
        params = cache.folds[0].y_train_transformed.new_tensor(x)
        alpha, gamma, weights = params[0].exp(), params[1:n+1].exp(), params[-n:]
        # The optimizer point is already on the host. Never read a CUDA
        # scalar to decide whether to skip a matrix operation.
        zero = np.asarray(x[-n:]) == 0
        active = np.flatnonzero(~zero).tolist()
        if len(active) == n:
            opts = dict(gammas=gamma, weights=weights, kernel_types=cache.kernel_types)
        elif active:
            opts = dict(gammas=torch.stack([gamma[j] for j in active]),
                        weights=torch.stack([weights[j] for j in active]),
                        kernel_types=[cache.kernel_types[j] for j in active])

        def assemble(distances, *, validation=False):
            if not active:
                return params.new_zeros(distances[0].shape)
            if len(active) != n:
                distances = [distances[j] for j in active]
            if enabled("float32_storage"):
                return _promoted_kernel(distances, **opts)
            if validation and enabled("stream_validation"):
                out = params.new_empty(distances[0].shape)
                for j, d in enumerate(distances):
                    for a, tile in slabs(d, params.device):
                        target = out[a:a+len(tile)]
                        term = radial_torch(tile, opts["gammas"][j], opts["kernel_types"][j])
                        if j == 0:
                            target.copy_(term.mul_(opts["weights"][j]))
                        else:
                            target.addcmul_(term, opts["weights"][j])
                        del term
                return out
            return composite_kernel_from_distances_pytorch(distances, device=params.device, **opts)

        if profile:
            matrices = 2 * len(cache.folds)
            profile.terms['forward'] += matrices * len(active)
            profile.terms['forward_skipped'] += matrices * (n - len(active))
            if gradient and not defer_gradient:
                profile.terms['bandwidth'] += matrices * len(active)
                profile.terms['bandwidth_skipped'] += matrices * (n - len(active))
        rows = []
        for i, fold in enumerate(cache.folds):
            with profile.phase('train_kernel') if profile else nullcontext():
                train = assemble(fold.train_distances)
                train.diagonal().add_(alpha)
            with profile.phase('cholesky') if profile else nullcontext():
                try:
                    if enabled("tiled"):
                        # The train Gram is symmetric. Use a column-major view for LAPACK/cuSOLVER.
                        factor = train.T
                        torch.linalg.cholesky(factor, out=factor)
                    else:
                        factor = torch.linalg.cholesky(train)
                except torch.linalg.LinAlgError as exc:
                    raise FoldCholeskyError(i, str(exc)) from exc
            del train
            with profile.phase('primal_solve') if profile else nullcontext():
                c = torch.cholesky_solve(fold.y_train_transformed.reshape(-1, 1), factor).flatten()
            with profile.phase('validation_kernel') if profile else nullcontext():
                val = assemble(fold.validation_train_distances, validation=True)
            prediction, slope = _inverse_and_slope(fold.target_transformer, val @ c)
            error = prediction - fold.y_validation_torch.flatten()
            eps = 1e-4 * _fold_scale(fold) if epsilons is None else epsilons[i]
            radius = (error.square() + eps**2).sqrt()
            row = torch.stack((error.abs().mean(), radius.mean() - eps))
            if gradient:
                g = (slope / error.numel()) * error / radius
                # Reuse the primal factor for the adjoint, independent of parameter count.
                with profile.phase('adjoint_solve') if profile else nullcontext():
                    v = torch.cholesky_solve((val.T @ g)[:, None], factor).flatten()
            del factor, val
            if gradient:
                if adjoints is not None:
                    adjoints.append((c, g, v))
                if defer_gradient:
                    if adjoints is None:
                        raise ValueError("Deferred gradients require adjoint storage")
                    rows.append(row)
                    continue
                with profile.phase('gradient') if profile else nullcontext():
                    deriv = _contract(fold.validation_train_distances, g, c, gamma, weights, cache.kernel_types, zero=zero)
                    deriv -= _contract(fold.train_distances, v, c, gamma, weights, cache.kernel_types, zero=zero)
                row = torch.cat((row, (-alpha * v.dot(c)).reshape(1), deriv))
            rows.append(row)
        values = torch.stack(rows).cpu().numpy()
        if profile:
            profile.collect()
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


def optimize(cache, alpha_bounds, prior, legal, seed, prefix, journal, clock, *, build_alternate=None, source_blocks=None):
    n = cache.n_components
    deadline = clock.started + clock.budget
    lo, hi = np.log([alpha_bounds, *prior]).T
    bounds = [*np.log([alpha_bounds, *legal]), *([(0., 1.)] * n)]
    sobol = qmc.Sobol(2*n+1, scramble=True, seed=seed).random_base2(7)[:96]
    weights = -np.log(np.maximum(sobol[:, n+1:], 1e-15))
    weights[::4] = 1.
    points = np.column_stack((lo + (hi-lo)*sobol[:, :n+1], weights / weights.sum(1)[:, None]))
    delayed = clock.arm == "g25"
    source_blocks = source_blocks or tuple(range(n))
    mixture = clock.arm == "g3"
    blocks = list(range(n))
    name = {"g3": "G3", "g2": "G2", "g25": "G2.5"}.get(clock.arm, "G1")
    screen_end = clock.started + .15 * clock.budget if delayed or mixture else deadline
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
        if name != "G1":
            params["kernel_types"] = list(current.kernel_types)
        if mixture:
            params["kernel_blocks"] = [source_blocks[i] for i in blocks]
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
        if scores and perf_counter() >= screen_end:
            break
        scores.append(trial(x, i, 0)[0])
    # Freeze the smoothing scale before refinement so line searches optimize
    # one fixed objective. Only inner-CV residuals from the Sobol screen enter.
    if clock.arm == "g1_adaptive":
        epsilons = np.clip(-.01 * best.best_split_scores_, 1e-12 * scales, 1e-6 * scales)
    journal.append(dict(event="g1_smoothing", arm=clock.arm, fold_training_sd=scales,
                        screen_fold_mae=-best.best_split_scores_, refinement_epsilon=epsilons))
    selected = _starts(points, scores, np.r_[hi-lo, np.ones(n)])

    def starts():
        return [(scores[i], i, points[i]) for i in selected]

    jac = np.r_[np.zeros(n+1), np.ones(n)]
    constraint = dict(type="eq", fun=lambda x: x[n+1:].sum()-1, jac=lambda x: jac)
    scale = max(min(scores), 1e-15)

    def refine(start, cutoff, rung, restart=False):
        error, branch, point = start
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
            if not restart:
                break
            branch = next(reserve, None)
            if branch is None:
                break
            point = points[branch]
        return incumbent

    def halve(branches, shares, end_time):
        for rung, share in enumerate(shares, 1):
            now = perf_counter()
            end = now + (end_time-now)*share/sum(shares[rung-1:])
            survivors = []
            for j, branch in enumerate(branches):
                now = perf_counter()
                cutoff = now + (end-now)/(len(branches)-j)
                survivors.append(refine(branch, cutoff, rung, restart=rung == 4))
            branches = sorted(survivors, key=lambda b: b[0])[:max(1, len(survivors)//2)]
        return branches

    def incumbent_point():
        params = best.best_params_
        return np.r_[np.log(params[prefix+"alpha"]), np.log(params[prefix+"gammas"]),
                     params[prefix+"kernel_weights"]]

    if delayed:
        # Spend any unused screening time on the default families.
        original = tuple(cache.kernel_types)
        branches = halve(starts(), [64, 48], clock.started + .50 * clock.budget)
        default = (-best.best_score_, branches[0][1], incumbent_point())
        journal.append(dict(event="default_refined", score=best.best_score_, kernel_types=original))
    sweep_end = clock.started + .65 * clock.budget if delayed else deadline
    if name in ("G2", "G2.5") and perf_counter() < sweep_end:
        # G2 screens at the best Sobol point. G2.5 uses the refined default.
        options = ("rbf", "laplacian", "matern32", "matern52", "rational_quadratic")
        lead = default[1] if delayed else selected[0]
        anchor = default[2] if delayed else points[lead]
        params = best.best_params_.copy()
        score = best.best_score_
        centers = _gamma_centers_from_distance_cache(cache, legal)

        def fit_family(block, candidate_cache, candidates):
            winner = SimpleNamespace(best_score_=-np.inf)
            for candidate in candidates:
                if perf_counter() >= sweep_end:
                    raise _Deadline
                values = {k: v[0] for k, v in candidate.items()}
                x = anchor.copy()
                x[1:n+1] = np.log(values[prefix + "gammas"])
                mae, _, _ = trial(x, lead, -1, alternate=candidate_cache, block=block)
                if -mae > winner.best_score_:
                    winner = SimpleNamespace(best_score_=-mae, best_params_=values)
            return winner

        completed = 0
        try:
            order = np.argsort(-anchor[n+1:], kind="stable") if delayed else range(n)
            for i in order:
                if perf_counter() >= sweep_end:
                    raise _Deadline
                cache, params, score, _ = search_block(
                    cache, i, params, score, legal[i], centers[i], options, prefix=prefix,
                    fit=fit_family, build=build_alternate, adaptive=True)
                completed += 1
        except _Deadline:
            # A candidate from an interrupted block can still win the final refit.
            pass
        # A partially evaluated block can still improve the global incumbent.
        if delayed:
            score = best.best_score_
        chosen = best.best_params_[prefix+"kernel_types"] if delayed else cache.kernel_types
        journal.append(dict(event="kernel_family_selected", kernel_types=chosen,
                            completed_blocks=completed, score=score))
        if not delayed and perf_counter() < deadline:
            # Transfer bandwidths by the distance median. Only the winning
            # screen point already has a valid score under the new assignment.
            new_centers = _gamma_centers_from_distance_cache(cache, legal)
            points[:, 1:n+1] += np.log(np.divide(new_centers, centers))
            points[:, 1:n+1] = np.clip(points[:, 1:n+1], *np.log(legal).T)
            points[lead, 1:n+1] = np.log(params[prefix + "gammas"])
            for i in selected[1:]:
                scores[i] = np.inf
            scores[lead] = -score
    reserve = iter(i for i in np.argsort(scores) if i not in selected)
    if mixture:
        from g3 import expand
        base, extras = cache, {}
        lead = halve(starts(), [64, 48], clock.started + .50 * clock.budget)[0][1]
        rng = np.random.default_rng(seed)
        # Two active-set updates. Each reopens the best exact-CV incumbent,
        # including when the previous expansion made no progress.
        for cycle, fraction in enumerate((.75, 1.), 1):
            end = clock.started + fraction * clock.budget
            if perf_counter() >= end:
                continue
            screen_limit = end - .15 * clock.budget
            cache = base
            cache, blocks, x = expand(base, extras, best.best_params_, prefix, legal,
                build_alternate, lambda: perf_counter() >= screen_limit, journal, cycle, epsilons,
                source_blocks=source_blocks)
            n = len(blocks)
            bounds = [*np.log([alpha_bounds, *(legal[i] for i in blocks)]), *([(0., 1.)] * n)]
            jac = np.r_[np.zeros(n+1), np.ones(n)]
            constraint = dict(type="eq", fun=lambda x: x[n+1:].sum()-1, jac=lambda x: jac)
            scale = max(-best.best_score_, 1e-15)
            incumbent = refine((-best.best_score_, lead, x), end, cycle+2)
            # If SLSQP converges early, restart locally in the current term layout.
            while perf_counter() < end:
                point = incumbent[2].copy()
                low, high = np.asarray(bounds[:n+1]).T
                point[:n+1] = np.clip(point[:n+1] + rng.normal(size=n+1), low, high)
                point[n+1:] = .9 * point[n+1:] + .1 / n
                attempt = refine((np.inf, lead, point), end, cycle+2)
                if attempt[0] < incumbent[0]:
                    incumbent = attempt
    elif delayed:
        def switch(types):
            # Keep one GPU cache. Rebuild only blocks that cross metrics.
            nonlocal cache
            for i, family in enumerate(types):
                if perf_counter() >= deadline:
                    return False
                if cache.kernel_types[i] != family:
                    cache = restore_block(cache, i, family, build_alternate)
            return True

        alternative = tuple(best.best_params_[prefix+"kernel_types"])
        winner, types = default, original
        if alternative != original:
            challenger = (-best.best_score_, default[1], incumbent_point())
            # Give each side a quarter of the remaining time, including switches.
            now = perf_counter()
            quarter = max(0., deadline-now)/4
            if switch(alternative):
                challenger = refine(challenger, now+quarter, 3)
            default_end = min(now+2*quarter, perf_counter()+quarter)
            if switch(original):
                default = refine(default, default_end, 3)
            winner, types = ((challenger, alternative) if challenger[0] < default[0]
                             else (default, original))
            journal.append(dict(event="family_competition", default_mae=default[0],
                                alternate_mae=challenger[0], kernel_types=types))
        if switch(types):
            refine(winner, deadline, 4, restart=True)
    else:
        scale = max(min(scores), 1e-15)
        halve(starts(), [64, 48, 40, 30], deadline)
    stage.finish(stop_reason="time_budget" if perf_counter() >= deadline else "starts_exhausted")
    attach_random_search_history(best, scoring="neg_mean_absolute_error")
    return best
