"""Contract kernel derivatives and adjoints in full or streamed blocks."""
from composite_krr.backends.packed_distances import PackedDistances
from composite_krr.backends.torch_runtime import require_torch
from composite_krr.cv.memory import compute_matrix, enabled, slabs
from composite_krr.kernels.functions import radial_torch
from composite_krr.kernels.metrics import decode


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
