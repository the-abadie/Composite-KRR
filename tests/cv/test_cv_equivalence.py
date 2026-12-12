"""Fixed-point arithmetic gate for packed, streamed and tiled CV on one device."""
import importlib.util
import unittest
from functools import partial
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler


def check_equivalence(device):
    import torch

    from composite_krr.backends.packed_distances import direct_packed, pack_distances
    from composite_krr.backends.torch_cache import (
        TorchDistanceCache,
        TorchFoldDistanceCache,
    )
    from composite_krr.cv.memory import slabs, using, validation_host
    from composite_krr.search.kite.objective import evaluate
    from composite_krr.search.kite.refinement import deferred_gradient

    n = 537
    rng = np.random.default_rng(91)
    x = rng.normal(size=(n + 127, 13))
    x[-1] = x[12] = x[0]
    y = rng.normal(size=(len(x), 1))
    scaler = StandardScaler().fit(y[:n])
    tensor = partial(torch.as_tensor, device=device)
    d = [tensor(cdist(x, x[:n], metric)) for metric in ('sqeuclidean', 'cityblock')]
    names = ['power:1.7', 'laplacian', 'matern32']
    points = [np.r_[np.log([ridge, .06, .07, .03]), 1.7, weights]
              for ridge, weights in [(.03, [.4, .6, 0.]), (.001, [.4, .5, .1])]]

    def measure(options):
        tiled = partial(slabs, elements=23*n)
        with (using(options),
              patch('composite_krr.search.kite.objective.slabs', tiled),
              patch('composite_krr.search.kite.gradients.slabs', tiled)):
            if 'tiled' in options:
                train = [direct_packed(x[:n], p=p, squared=p == 2, block_size=256,
                                       dtype='float64', device=device) for p in (2, 1)]
                for matrix in train:
                    dense = matrix.dense()
                    torch.testing.assert_close(dense, dense.T, atol=0, rtol=0)
            else:
                train = [pack_distances(m[:n], 128) for m in d]
            val = [m[n:] for m in d]
            if 'stream_validation' in options:
                val = [validation_host(m) for m in val]
            fold = TorchFoldDistanceCache(0, train + train[:1], val + val[:1],
                tensor(scaler.transform(y[:n])), y[n:], tensor(y[n:]), scaler)
            cache = TorchDistanceCache([fold], ['a','b','c'], names, ['standard']*3,
                                       [None]*3, [False]*3, torch.device(device), torch.float64)
            for point in points:
                vectors = []
                mae, loss, _ = evaluate(cache, point, adjoints=vectors, defer_gradient=True)
                grad = deferred_gradient(cache, point, vectors)
                yield np.r_[mae, loss, grad, *(v.cpu().numpy() for v in vectors[0])]

    reference = np.stack(list(measure([])))
    for options in [['stream_validation'], ['tiled'], ['stream_validation', 'tiled']]:
        actual = np.stack(list(measure(options)))
        np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-9, equal_nan=False)
        delta = abs(actual - reference)
        print('CV equivalence', device, options, 'max absolute errors in MAE/loss, gradient, vectors',
              *(float(part.max()) for part in np.split(delta, [2, 10], axis=1)), flush=True)


class EquivalenceTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch is optional')
    def test_fixed_points(self):
        check_equivalence('cpu')


if __name__ == '__main__':
    check_equivalence('cuda:0')
