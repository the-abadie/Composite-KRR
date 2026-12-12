import unittest

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from composite_krr.config import KRRConfig
from composite_krr.config.schema import DescriptorConfig
from composite_krr.cv.cache import build_distance_cache
from composite_krr.data.preprocessing import (
    descriptor_preprocessing,
    make_data_preprocessor,
)
from composite_krr.estimators import CompositeKRREstimator
from composite_krr.estimators.saved_model import SavedExactModel
from tests.data.test_spatial_dct import samples


class ClipSigmaTests(unittest.TestCase):
    def test_optional_config(self):
        fields = dict(id="a", path="a.npy")
        default = DescriptorConfig(**fields)
        self.assertNotIn("clip_sigma", default.model_dump())
        self.assertEqual(descriptor_preprocessing(default), "standard")
        for bad in (0, -1, True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                DescriptorConfig(**fields, clip_sigma=bad)
        with self.assertRaises(ValueError):
            DescriptorConfig(**fields, clip_sigma=5, normalization="none")

    def test_caps_and_fold_distances(self):
        x = np.random.default_rng(4).normal(size=(180, 3))
        x[:2, :2] = [[10000, 0], [0, -10000]]
        original = x.copy()
        for cap in (5, 10):
            d = DescriptorConfig(id="a", path="a.npy", clip_sigma=cap)
            recipe = descriptor_preprocessing(d)
            cv = KFold(3)
            cache = build_distance_cache(samples(x), x[:, 2], cv, names=["a"],
                kernel_types=["rbf"], normalizations=[recipe], n_jobs=1)
            for fold, (tr, va) in zip(cache.folds, cv.split(x), strict=True):
                z = StandardScaler().fit(x[tr]).transform(x).clip(-cap, cap)
                self.assertEqual((z.min(), z.max()), (-cap, cap))
                np.testing.assert_allclose(fold.train_distances[0],
                    cdist(z[tr], z[tr], "sqeuclidean"), atol=1e-12)
                np.testing.assert_allclose(fold.validation_train_distances[0],
                    cdist(z[va], z[tr], "sqeuclidean"), atol=1e-12)
        np.testing.assert_array_equal(original, x)

    def test_saved_model_and_spatial_order(self):
        x = np.arange(36.).reshape(12, 3)
        y = np.sin(x[:, 0])
        spec = KRRConfig.from_mapping({"descriptors": [{"id": "a", "path": "a.npy",
            "clip_sigma": 1.25, "spatial_dct": {"block_size": 3, "n_components": 2}}],
            "target": {"path": "y.npy", "normalization": "none"}, "split": {"mode": "random", "n_train": 12},
            "output": {"directory": "unused"}}).spec
        recipe = descriptor_preprocessing(spec.descriptors[0])
        self.assertEqual(list(make_data_preprocessor(recipe).named_steps), ["scaler", "clip", "spatial_dct"])
        est = CompositeKRREstimator(names=["a"], kernel_types=["rbf"], normalizations=[recipe],
            compute_dtype="float64", gammas=[.2], kernel_weights=[1.], alpha=.1).fit(samples(x), y)
        saved = SavedExactModel(spec, [x], y, est.model_.dual_coef_, [.2], [1.], .1)
        np.testing.assert_allclose(saved.predict([x+100]), est.predict(samples(x+100)), atol=1e-12)
