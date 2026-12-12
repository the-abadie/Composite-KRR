"""Projection, simplex geometry and stopping rules for KITE."""

import numpy as np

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
