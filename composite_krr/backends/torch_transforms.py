"""Invert fitted target transforms for batched predictions."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from composite_krr.backends.torch_cache import TorchFoldDistanceCache
from composite_krr.backends.torch_runtime import (
    require_torch,
)
from composite_krr.cv.targets import inverse_transform_target


def _inverse_transform_prediction_batch_pytorch(
    fold: TorchFoldDistanceCache,
    y_pred_batch,
):
    if fold.baseline_validation is not None:
        y_pred_batch = y_pred_batch + fold.baseline_validation
    return _inverse_transform_tensor_pytorch(fold.target_transformer, y_pred_batch)


def _inverse_transform_tensor_pytorch(transformer, values):
    if transformer is None:
        return values

    class_name = transformer.__class__.__name__
    if class_name == "ReadoutInverse":
        out = _inverse_transform_tensor_pytorch(transformer.transformer, values)
        if out is None:
            return None
        torch = require_torch()
        scale = torch.as_tensor(transformer.scale, dtype=values.dtype, device=values.device)
        baseline = torch.as_tensor(transformer.baseline, dtype=values.dtype, device=values.device)
        return out * scale + baseline
    if class_name == "Pipeline":
        out = values
        for _, step in reversed(transformer.steps):
            out = _inverse_transform_tensor_pytorch(step, out)
            if out is None:
                return None
        return out

    if class_name == "StandardScaler":
        return _inverse_standard_scaler_pytorch(transformer, values)

    if class_name in {"AsinhIQRTransformer", "SignedLogIQRTransformer"}:
        torch = require_torch()
        scale = torch.as_tensor(transformer.scale_, dtype=values.dtype, device=values.device)
        out = (torch.sinh(values) if class_name == "AsinhIQRTransformer" else
               torch.sign(values) * torch.expm1(torch.abs(values))) * scale
        if transformer.center:
            out = out + torch.as_tensor(transformer.center_, dtype=values.dtype, device=values.device)
        return out

    if class_name in {"PowerTransformer", "BoundedYeoJohnsonTransformer"}:
        return _inverse_power_transformer_pytorch(transformer, values)

    if class_name == "FunctionTransformer":
        return _inverse_function_transformer_pytorch(transformer, values)

    return None


def _inverse_power_transformer_pytorch(transformer, values):
    """Invert fitted power targets on-device using sklearn's inverse formulas."""
    torch = require_torch()
    if getattr(transformer, "smooth_inverse", False):
        if len(transformer.z_min_) == 1:
            edge = values.clamp(float(transformer.z_min_[0]), float(transformer.z_max_[0]))
        else:
            edge = values.clamp(values.new_tensor(transformer.z_min_), values.new_tensor(transformer.z_max_))
        values = edge + (values - edge).tanh()
    if transformer.standardize:
        values = _inverse_standard_scaler_pytorch(transformer._scaler, values)
        if values is None:
            return None
    result = torch.empty_like(values)
    for column, power in enumerate(transformer.lambdas_):
        y = values[..., column]
        if transformer.method == "box-cox":
            result[..., column] = (torch.exp(y) if power == 0 else
                torch.exp(torch.log1p(power * y) / power))
        elif transformer.method == "yeo-johnson":
            positive = y >= 0
            result[..., column][positive] = (torch.expm1(y[positive])
                if abs(power) < np.spacing(1.) else
                torch.pow(power * y[positive] + 1, 1 / power) - 1)
            other = 2 - power
            result[..., column][~positive] = (-torch.expm1(-y[~positive])
                if abs(other) < np.spacing(1.) else
                1 - torch.pow(-other * y[~positive] + 1, 1 / other))
        else:
            return None
    return result


def _inverse_standard_scaler_pytorch(transformer, values):
    torch = require_torch()
    scale = getattr(transformer, "scale_", None)
    mean = getattr(transformer, "mean_", None)
    if scale is None or mean is None:
        return None

    scale = np.asarray(scale, dtype=float).reshape(-1)
    mean = np.asarray(mean, dtype=float).reshape(-1)
    n_targets = 1 if values.ndim == 1 else int(values.shape[-1])
    if scale.size not in {1, n_targets} or mean.size not in {1, n_targets}:
        return None
    if scale.size == mean.size == 1:
        return values * float(scale[0]) + float(mean[0])

    broadcast_shape = [1] * values.ndim
    broadcast_shape[-1] = scale.size
    scale_t = torch.as_tensor(
        scale,
        dtype=values.dtype,
        device=values.device,
    ).reshape(broadcast_shape)
    broadcast_shape[-1] = mean.size
    mean_t = torch.as_tensor(
        mean,
        dtype=values.dtype,
        device=values.device,
    ).reshape(broadcast_shape)
    return values * scale_t + mean_t


def _inverse_function_transformer_pytorch(transformer, values):
    torch = require_torch()
    inverse_func = getattr(transformer, "inverse_func", None)
    if inverse_func is None:
        return values

    func_name = getattr(inverse_func, "__name__", "")
    if func_name in {"_identity", "identity"}:
        return values
    if func_name == "_negate":
        return -values
    if func_name == "_signed_square":
        return torch.sign(values) * torch.square(values)
    if func_name == "_cube":
        return torch.pow(values, 3)
    if inverse_func is np.exp or func_name == "exp":
        return torch.exp(values)
    if inverse_func is np.expm1 or func_name == "expm1":
        return torch.expm1(values)

    return None


def _inverse_transform_prediction_batch(
    fold: TorchFoldDistanceCache,
    y_pred_batch,
) -> list[NDArray]:
    if fold.baseline_validation is not None:
        y_pred_batch = y_pred_batch + fold.baseline_validation
    y_pred_np = y_pred_batch.detach().cpu().numpy()
    return [
        inverse_transform_target(fold.target_transformer, y_pred)
        for y_pred in y_pred_np
    ]
