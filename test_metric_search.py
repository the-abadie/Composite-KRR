import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler

from kernels import pairwise_kernel, radial_numpy
from metric_search import FeatureMap, families_for
from run_config import KRRConfig, run


class MetricTests(unittest.TestCase):
    def test_wasserstein(self):
        x = np.array([[0., 2., 0., 0., 0., 0.], [2., 1., 1., 0., 0., 3.], [0., 8., 0., 0., 0., 0.]])
        w = FeatureMap("w1_2").transform(x, None)
        expected = wasserstein_distance([1], [0,1,2], [1], [2,1,1]) + 3
        self.assertAlmostEqual(np.abs(w[0]-w[1]).sum(), expected)
        np.testing.assert_array_equal(w[0], w[2])
        with self.assertRaises(ValueError):
            FeatureMap("w1_2").transform(-x, None)

    def test_feature_maps_and_psd(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(21, 4))
        x[:, 3] = x[:, 1]
        w = FeatureMap("mahalanobis").fit(x[:15])
        z = w.transform(None, x)
        cov = .9*x[:15].T@x[:15]/15 + .1*np.eye(4)
        np.testing.assert_allclose(cdist(z,z), cdist(x,x,"mahalanobis",VI=np.linalg.inv(cov)), atol=1e-10)
        z = FeatureMap("cosine").transform(x, None)
        np.testing.assert_allclose(cdist(z,z,"sqeuclidean"), 2*cdist(x,x,"cosine"), atol=1e-10)
        for metric in ("l1", "l2", "cosine", "mahalanobis", "w1_2"):
            for name in families_for(metric):
                k = pairwise_kernel(z, metric=name, gamma=.8)
                self.assertGreater(np.linalg.eigvalsh(k).min(), -1e-9)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch unavailable")
class MetricTorchTests(unittest.TestCase):
    def test_gradients_and_profiles(self):
        import torch
        from g1 import evaluate
        from g4 import deferred_gradient
        from pytorch_backend import TorchDistanceCache, TorchFoldDistanceCache
        from composite_krr.packed_distances import pack_distances
        rng = np.random.default_rng(31)
        x = rng.normal(size=(23, 4))
        x[1] = x[0]
        y = rng.normal(size=(23, 1))
        scaler = StandardScaler().fit(y[:15])
        names = ["power:1.6", "l1:matern32", "cosine:exponential", "w1_2:rational_quadratic"]
        ds = [torch.tensor(cdist(x,x[:15],m)) for m in ("sqeuclidean","cityblock")]*2
        fold = TorchFoldDistanceCache(0, [pack_distances(d[:15], 4) for d in ds],
            [d[15:] for d in ds], torch.tensor(scaler.transform(y[:15])), y[15:], torch.tensor(y[15:]), scaler)
        cache = TorchDistanceCache([fold], list("abcd"), names, ["none"]*4, [None]*4, [False]*4,
                                   torch.device("cpu"), torch.float64)
        p = np.r_[np.log([.1,.2,.4,.3,.1]),1.6,.1,.2,.4,.3]
        vectors = []
        _, _, grad = evaluate(cache,p,adjoints=vectors)
        np.testing.assert_allclose(deferred_gradient(cache,p,vectors), grad, atol=1e-10)
        for step, expected in zip(np.eye(len(p))*1e-5, grad):
            diff = evaluate(cache,p+step,False)[1] - evaluate(cache,p-step,False)[1]
            self.assertAlmostEqual(diff/2e-5, expected, places=6)
        for name in names:
            from kernels import radial_torch
            t = ds[0].clone()
            np.testing.assert_allclose(radial_torch(t, .4, name, out=t), radial_numpy(ds[0].numpy(), .4, name))

    def test_end_to_end(self):
        for strategy in ("m1", "m2", "m3"):
            with self.subTest(strategy=strategy), TemporaryDirectory() as directory:
                root = Path(directory)
                x = np.random.default_rng(7).lognormal(size=(45, 4))
                np.save(root/'x.npy', x)
                np.save(root/'z.npy', x[:, :2]**2)
                np.save(root/'y.npy', np.sin(x[:,0]) + .5*x[:,1])
                out = root/'g4h20'/'seed_1'
                cfg = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id=k, path=str(root/f'{k}.npy'), kernel=f)
                                 for k,f in [('x','rbf'),('z','laplacian')]],
                    target=dict(path=str(root/'y.npy'), normalization='standard'),
                    split=dict(mode='random', n_train=36, n_folds=3),
                    search=dict(paired_optimizer='g4h20', g4_budget=dict(starts=2, initial_evaluations=12,
                        cycles=2, cycle_evaluations=16, metric_strategy=strategy,
                        wasserstein_channels={'x':2} if strategy=='m3' else {})),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed')),
                    reporting=dict(kernel_alignment=dict(enabled=True, include_target=True)),
                    output=dict(directory=str(out)), verbosity=0))
                run(cfg)
                events = [json.loads(line) for line in (out/'search_history.jsonl').read_text().splitlines()]
                screens = [e for e in events if e['event']=='g3_screen']
                self.assertTrue(screens and all(e['extra_metrics']<=3 for e in screens))
                names = {r[2] for r in screens[0]['directions']}
                if strategy == 'm3':
                    for metric in ('mahalanobis','cosine','w1_2'):
                        self.assertIn(metric+':rbf',names)
                elif strategy == 'm2':
                    self.assertIn('l1:matern32', names)
                else:
                    self.assertTrue(any(f.startswith('power:') and float(f[6:])<2
                        for e in events if e['event']=='trial' for f in e['params']['kernel_types']))
                self.assertTrue(np.isfinite(np.load(out/'y_predictions.npy')).all())
