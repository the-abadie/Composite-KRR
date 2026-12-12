"""Input contracts shared by cached scoring and the two exact estimators."""
import unittest

import numpy as np

from composite_krr.backends import torch_scoring as pytorch_backend
from composite_krr.backends.numpy_solver import CompositeKRR, KernelComponent
from composite_krr.backends.torch_solver import CompositeTorchKRR
from composite_krr.cv import nystrom_scoring as nystrom_cache, scoring as cached_scoring


class EstimatorInputTests(unittest.TestCase):
    def test_single_candidate_with_product_weights(self):
        for backend in (cached_scoring, nystrom_cache, pytorch_backend):
            with self.subTest(backend=backend.__name__):
                arrays = backend._validate_candidate_arrays(
                    0.1, [0, 2], [0, 0.2, 0.8], n_components=2, n_terms=3,
                )
                for actual, expected in zip(arrays, ([0.1], [[0, 2]], [[0, 0.2, 0.8]])):
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(actual.dtype, np.dtype(float))

    def test_invalid_candidates(self):
        for backend in (cached_scoring, nystrom_cache, pytorch_backend):
            for alpha, gamma, weight, message in (
                ([1, 2], [1], [[1], [1]], "gammas must have shape"),
                ([1, 2], [[1], [1]], [1], "weights must have shape"),
                (0, [1], [1], "alphas must be finite and positive"),
                (np.inf, [1], [1], "alphas must be finite and positive"),
                (1, [np.nan], [1], "gammas must be finite and non-negative"),
                (1, [-1], [1], "gammas must be finite and non-negative"),
                (1, [1], [np.inf], "weights must be finite and non-negative"),
                (1, [1], [-1], "weights must be finite and non-negative"),
            ):
                with self.subTest(backend=backend.__name__, message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        backend._validate_candidate_arrays(alpha, gamma, weight, n_components=1)

    def test_blocks_preserve_order_and_sample_axis(self):
        components = [KernelComponent(name, 1, 1, "rbf") for name in ("a", "b")]
        for cls in (CompositeKRR, CompositeTorchKRR):
            model = cls(components=components, alpha=1, dtype=np.float32)
            blocks = [np.arange(8).reshape(2, 2, 2), np.array([3, 4])]
            with self.subTest(model=cls.__name__):
                first, second = model._prepare_blocks(iter(blocks))
                np.testing.assert_array_equal(first, np.arange(8).reshape(2, 4))
                np.testing.assert_array_equal(second, [[3], [4]])
                self.assertEqual(first.dtype, np.float32)
                with self.assertRaisesRegex(ValueError, "block b has 1 samples"):
                    model._prepare_blocks([blocks[0], [1]])
                with self.assertRaisesRegex(ValueError, "block a has 2 samples"):
                    model._prepare_blocks(blocks, n_samples=3)
                with self.assertRaisesRegex(ValueError, "block a must have a sample axis"):
                    model._prepare_blocks([0, blocks[1]])
                with self.assertRaisesRegex(ValueError, "Expected 2 descriptor blocks"):
                    model._prepare_blocks([blocks[0]])
