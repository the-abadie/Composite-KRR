"""Independent reference kernels for direct, cached and packed execution."""
import importlib.util
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.distance import cdist
from sklearn.gaussian_process.kernels import Matern, RationalQuadratic

from composite_krr.config import KRRConfig
from composite_krr.cv.prediction import composite_kernel_from_distances
from composite_krr.estimators import CompositeKRREstimator, CompositeNystromKRREstimator
from composite_krr.reporting.alignment import (
    analyze_kernel_alignment,
    centered_kernel_alignment,
)

FAMILIES = ["matern32", "matern52", "rational_quadratic"]
GAMMAS = [0.23, 0.6, 1.2]
WEIGHTS = [0.2, 0.3, 0.5]


def reference(x, y, gammas):
    a, b, c = 1 / np.sqrt(2 * np.asarray(gammas))
    return [Matern(a, nu=1.5)(x, y), Matern(b, nu=2.5)(x, y),
            RationalQuadratic(c, alpha=1.0)(x, y)]


class RadialTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(101).normal(size=(17, 4))
        self.x[-1] = self.x[0]
        self.X = np.empty((17, 3), dtype=object)
        for i in range(3):
            self.X[:, i] = list(self.x)
        self.y = np.sin(self.x[:, 0])

    def test_fixed_and_search_config(self):
        data = dict(descriptors=[dict(id=k, kernel=k, path=k + ".npy") for k in FAMILIES],
                    target={"path": "y.npy"}, split={"mode": "random", "n_train": 10},
                    execution={"backend": "pytorch"}, output={"directory": "out"})
        KRRConfig.from_mapping(data)
        options = dict(kernel_family_cv=True, kernel_family_candidates=FAMILIES,
                       bayesian={"trials": 19, "rounds": 1})
        KRRConfig.from_mapping(data | {"search": options})
        for change in (dict(kernel_family_cv=False), dict(kernel_family_candidates=FAMILIES[:2]),
                       dict(kernel_family_candidates=FAMILIES * 2), dict(bayesian={"trials": 18})):
            with self.assertRaises(ValueError):
                KRRConfig.from_mapping(data | {"search": options | change})

    def test_cached_numpy_reference_and_limits(self):
        for dtype in (np.float32, np.float64):
            d = cdist(self.x, self.x, "sqeuclidean").astype(dtype)
            for k, g, expected in zip(FAMILIES, GAMMAS, reference(self.x, None, GAMMAS)):
                for distance, gamma, target in [(d, g, expected), (d, 0, np.ones_like(d)),
                                                (np.array([[0, 1e30]], dtype=dtype), g, [[1, 0]])]:
                    original = distance.copy()
                    actual = composite_kernel_from_distances([distance], gammas=[gamma],
                                                            weights=[1], kernel_types=[k])
                    assert_allclose(actual, target, atol=2e-7 if dtype == np.float32 else 1e-14)
                    np.testing.assert_array_equal(distance, original)

    def check_predictions(self, backend, device):
        train = reference(self.x[:12], None, GAMMAS)
        cross = reference(self.x[12:], self.x[:12], GAMMAS)
        def combine(terms):
            return sum(w * k for w, k in zip(WEIGHTS, terms)) + 0.4 * terms[0] * terms[2]
        expected = combine(cross) @ np.linalg.solve(combine(train) + 0.1 * np.eye(12), self.y[:12])
        for cls, extra in [(CompositeKRREstimator, {}),
                           (CompositeNystromKRREstimator, dict(n_landmarks=12, landmark_selection="first"))]:
            model = cls(kernel_types=FAMILIES, gammas=GAMMAS, kernel_weights=WEIGHTS + [0.4],
                        kernel_products=[[0, 2]], normalizations="none", alpha=0.1,
                        backend=backend, pytorch_device=device, compute_dtype="float64", **extra)
            model.fit(self.X[:12], self.y[:12])
            assert_allclose(model.predict(self.X[12:]), expected, atol=1e-10)
            report = analyze_kernel_alignment(model, self.X[:12])
            self.assertAlmostEqual(report["alignment"][0][1], centered_kernel_alignment(*train[:2]))

    def test_numpy_predictions(self):
        self.check_predictions("numpy", "cpu")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
    def test_torch_predictions_and_batched_packed_cache(self):
        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.backends.torch_prediction import (
            composite_kernel_from_distances_pytorch as assemble,
        )

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            self.check_predictions("pytorch", device)
            for dtype in [torch.float32, torch.float64]:
                d = torch.tensor(cdist(self.x, self.x, "sqeuclidean"), dtype=dtype, device=device)
                packed = pack_distances(d, panel_size=4)
                gammas = [GAMMAS, GAMMAS[::-1]]
                for products in ([], [[0, 1]]):
                    weights = WEIGHTS + [0.7] * len(products)
                    with torch.no_grad():
                        result = assemble([packed] * 3, gammas=gammas, weights=[weights] * 2,
                                          kernel_types=FAMILIES, kernel_products=products)
                    self.assertEqual(result.device.type, device)
                    for row, gamma in zip(result, gammas):
                        terms = reference(self.x, None, gamma)
                        expected = sum(w * k for w, k in zip(weights, terms))
                        if products:
                            expected += 0.7 * terms[0] * terms[1]
                        assert_allclose(row.cpu().numpy(), expected, atol=3e-7 if dtype == torch.float32 else 1e-13)
                    torch.testing.assert_close(packed.dense(), d, rtol=0, atol=0)
