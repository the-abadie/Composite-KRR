"""Compute training-fold losses, adjoints and exact derivatives."""
from contextlib import nullcontext

import numpy as np

from composite_krr.backends.packed_distances import PackedDistances
from composite_krr.backends.torch_prediction import (
    composite_kernel_from_distances_pytorch,
)
from composite_krr.backends.torch_runtime import require_torch
from composite_krr.backends.torch_transforms import _inverse_transform_tensor_pytorch
from composite_krr.cv.memory import enabled, slabs
from composite_krr.data.readout import ReadoutInverse
from composite_krr.kernels.functions import radial_torch
from composite_krr.kernels.metrics import at_point
from composite_krr.search.kite.gradients import _contract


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
