"""Metric-specific feature maps and H20 kernel identifiers.

The cached quantity D is a squared Hilbert distance. For L1 and W1,
D is the unsquared L1 distance. Radial functions consume D directly.
"""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular

RADIALS = ("rbf", "matern32", "matern52", "rational_quadratic", "exponential")


@lru_cache(maxsize=1024)
def decode(name):
    if name == "laplacian":
        return "l1", "rbf", None
    if name.startswith(("power:", "mahalanobis:power:")):
        power = float(name.rsplit(":", 1)[1])
        if not 1 <= power <= 2:
            raise ValueError("Euclidean power must lie in [1, 2].")
        return ("mahalanobis" if name.startswith("mahalanobis:") else "l2"), "power", power
    metric, sep, radial = name.partition(":")
    if not sep:
        metric, radial = "l2", name
    if metric.startswith("w1_"):
        if int(metric[3:]) < 1:
            raise ValueError("Channel count must be positive.")
    elif metric not in ("l1", "l2", "cosine", "mahalanobis"):
        raise ValueError(f"Unknown distance metric {metric}")
    if radial not in RADIALS:
        raise ValueError(f"Unknown radial profile {radial}")
    return metric, radial, None


def metric_of(name):
    if ":" not in name:
        return "l1" if name == "laplacian" else "l2"
    return decode(name)[0]


def families_for(metric):
    for radial in RADIALS:
        if metric == "l2":
            yield radial
        elif metric == "l1" and radial == "rbf":
            yield "laplacian"
        else:
            yield f"{metric}:{radial}"


def powers(families):
    return [decode(f)[2] for f in families if decode(f)[1] == "power"]


def at_point(cache, x):
    """Bind continuous exponents to this trial without copying distance tensors."""
    n = cache.n_components
    if len(x) == 2*n + 1:
        return cache
    it = iter(x[n+1:-n])
    names = [f"{f.rsplit(':', 1)[0]}:{float(next(it))}" if decode(f)[1] == "power" else f
             for f in cache.kernel_types]
    return replace(cache, kernel_types=names)


@dataclass
class FeatureMap:
    metric: str
    factor: object = None

    def fit(self, standardized):
        if self.metric == "mahalanobis":
            # Fixed 10% shrinkage toward identity in standardized coordinates.
            cov = standardized.T @ standardized / len(standardized)
            cov *= .9
            cov.flat[::len(cov)+1] += .1
            self.factor = np.linalg.cholesky(cov)
        return self

    def transform(self, raw, standardized):
        if self.metric == "cosine":
            norm = np.linalg.norm(raw, axis=1, keepdims=True)
            return raw / np.where(norm > 0, norm, 1.)
        if self.metric == "mahalanobis":
            return solve_triangular(self.factor, standardized.T, lower=True,
                                    check_finite=False).T
        if self.metric.startswith("w1_"):
            channels = int(self.metric[3:])
            if raw.shape[1] % channels or np.any(raw < 0):
                raise ValueError("W1 requires equally sized, nonnegative ordered channels.")
            x = raw.reshape(len(raw), channels, -1)
            # Survival functions in bin units. An empty channel has its unit
            # mass one bin before the grid, giving an all-zero embedding.
            mass = x.sum(axis=2, keepdims=True)
            tail = np.cumsum(x[:, :, ::-1], axis=2)
            tail /= np.where(mass > 0, mass, 1.)
            return tail.reshape(raw.shape)
        return standardized


def fit_maps(standardized, blocks, families):
    shared = {}
    maps = []
    for i, name in zip(blocks, families, strict=True):
        key = i, metric_of(name)
        if key not in shared:
            shared[key] = FeatureMap(key[1]).fit(standardized[i])
        maps.append(shared[key])
    return maps


def apply_maps(raw, standardized, blocks, maps):
    shared = {}
    result = []
    for i, mapping in zip(blocks, maps, strict=True):
        key = i, mapping.metric
        if key not in shared:
            z = standardized[i]
            x = np.asarray(raw[i], dtype=z.dtype).reshape(len(z), -1)
            shared[key] = mapping.transform(x, z)
        result.append(shared[key])
    return result
