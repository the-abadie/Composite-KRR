import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler

from composite_krr.config import KRRConfig, run
from composite_krr.kernels.functions import pairwise_kernel, radial_numpy
from composite_krr.kernels.metrics import FeatureMap, families_for


class MetricTests(unittest.TestCase):
    def test_only_exact_constants_are_excluded_before_caching(self):
        from sklearn.model_selection import KFold

        from composite_krr.cv.cache import build_distance_cache
        x = np.empty((260, 2), dtype=object)
        x[:] = 1.
        settings = dict(names=['fixed', 'varying'], kernel_types=['rbf', 'rbf'],
                        normalizations=['none', 'none'], n_jobs=1)
        y = np.arange(len(x), dtype=float)
        with self.assertRaisesRegex(ValueError, 'All descriptor blocks are constant'):
            build_distance_cache(x, y, KFold(2), exclude_constant_blocks=True, **settings)
        x[-1, 1] = np.nextafter(1., 2.)
        cache = build_distance_cache(x, y, KFold(2), exclude_constant_blocks=True, **settings)
        self.assertEqual(cache.source_blocks, (1,))
        self.assertEqual(cache.names, ['varying'])
        self.assertTrue(all(len(f.train_distances) == 1 for f in cache.folds))
        full = build_distance_cache(x, y, KFold(2), **settings)
        self.assertEqual(full.nbytes, 2 * cache.nbytes)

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
    def test_near_duplicate_and_exact_self_distances(self):
        import torch

        from composite_krr.backends.torch_distances import _euclidean_squared
        from composite_krr.backends.torch_solver import _squared_euclidean_distance
        x = torch.tensor(np.random.default_rng(28).normal(size=(9, 600)))
        x[3] = x[1] + 1e-13
        x[6] = x[2]
        x[7] = 0
        ref = (x[1] - x[3]).square().sum()
        for d in (_euclidean_squared(x, x, 2, torch),
                  _squared_euclidean_distance(x, x, torch=torch),
                  _euclidean_squared(x, x.clone(), 3, torch)):
            self.assertTrue(torch.equal(d.diagonal(), torch.zeros_like(d.diagonal())))
            self.assertEqual(d[6, 2], 0)
            self.assertEqual(d[1, 3], ref)
            torch.linalg.cholesky(torch.exp(-d.sqrt()) + 1e-9 * torch.eye(len(x)))

    def test_gradients_and_profiles(self):
        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.backends.torch_cache import (
            TorchDistanceCache,
            TorchFoldDistanceCache,
        )
        from composite_krr.search.kite.objective import evaluate
        from composite_krr.search.kite.refinement import deferred_gradient
        rng = np.random.default_rng(31)
        x = rng.normal(size=(23, 4))
        x[1] = x[0]
        y = rng.normal(size=(23, 1))
        scaler = StandardScaler().fit(y[:15])
        names = ["power:1.6", "l1:matern32", "cosine:exponential", "w1_2:rational_quadratic",
                 "mahalanobis:power:1.3"]
        ds = [torch.tensor(cdist(x,x[:15],m)) for m in ("sqeuclidean","cityblock")]*2
        ds.append(ds[0] * 1.7)
        fold = TorchFoldDistanceCache(0, [pack_distances(d[:15], 4) for d in ds],
            [d[15:] for d in ds], torch.tensor(scaler.transform(y[:15])), y[15:], torch.tensor(y[15:]), scaler)
        cache = TorchDistanceCache([fold], list("abcde"), names, ["none"]*5, [None]*5, [False]*5,
                                   torch.device("cpu"), torch.float64)
        p = np.r_[np.log([.1,.2,.4,.3,.1,.6]),1.6,1.3,.1,.2,.2,.3,.2]
        vectors = []
        _, _, grad = evaluate(cache,p,adjoints=vectors)
        np.testing.assert_allclose(deferred_gradient(cache,p,vectors), grad, atol=1e-10)
        from dataclasses import replace

        from composite_krr.cv.memory import using
        def stored(dtype):
            return replace(cache, folds=[replace(fold,
                train_distances=[d.to(device=d.device, dtype=dtype) for d in fold.train_distances],
                validation_train_distances=[d.to(dtype) for d in fold.validation_train_distances])])
        compact = stored(torch.float32)
        with using(["float32_storage"]):
            errors, loss, derivative = evaluate(compact, p)
        promoted = replace(compact, folds=[replace(compact.folds[0],
            train_distances=[d.to(device=d.device, dtype=torch.float64) for d in compact.folds[0].train_distances],
            validation_train_distances=[d.double() for d in compact.folds[0].validation_train_distances])])
        reference = evaluate(promoted, p)
        for actual, expected in zip((errors, loss, derivative), reference):
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
        for step, expected in zip(np.eye(len(p))*1e-5, grad):
            diff = evaluate(cache,p+step,False)[1] - evaluate(cache,p-step,False)[1]
            self.assertAlmostEqual(diff/2e-5, expected, places=6)
        for name in names:
            from composite_krr.kernels.functions import radial_torch
            t = ds[0].clone()
            np.testing.assert_allclose(radial_torch(t, .4, name, out=t), radial_numpy(ds[0].numpy(), .4, name))

    def test_constant_blocks_match_manual_removal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(7).lognormal(size=(45, 4))
            np.save(root/'x.npy', x)
            np.save(root/'z.npy', x[:, :2]**2)
            np.save(root/'y.npy', np.sin(x[:, 0]) + .5*x[:, 1])

            def fit(label, names):
                out = root/label/'g4h20'/'seed_1'
                run(KRRConfig.from_mapping(dict(
                    descriptors=[dict(id=k, path=str(root/f'{k}.npy'),
                                      kernel='laplacian' if k == 'z' else 'rbf') for k in names],
                    target=dict(path=str(root/'y.npy'), normalization='standard'),
                    split=dict(mode='random', n_train=36, n_folds=3),
                    search=dict(paired_optimizer='g4h20', g4_budget=dict(starts=2, initial_evaluations=12,
                        cycles=2, cycle_evaluations=16, metric_strategy='m4c', wasserstein_channels={'x':2},
                        expansion_strategy='decoupled', admission_strategy='c1b')),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed')),
                    reporting=dict(kernel_alignment=dict(enabled=True, include_target=True)),
                    output=dict(directory=str(out)), verbosity=0)))
                return out, list(map(json.loads, (out/'search_history.jsonl').read_text().splitlines()))

            control, history = fit('manual', 'xz')
            constant = np.ones((45, 3))
            np.save(root/'a.npy', constant)
            constant[np.load(control/'test_idx.npy')] = 9
            np.save(root/'b.npy', constant)
            out, events = fit('automatic', 'axbz')
            settings = json.loads((out/'search_summary.json').read_text())['settings']
            self.assertEqual(settings['kernel_block_selection'],
                             dict(active_blocks=[1, 3], excluded_blocks=[0, 2], excluded_ids=['a', 'b']))
            trials = [e for e in events if e['event'] == 'trial']
            self.assertEqual([e['mean_score'] for e in trials],
                             [e['mean_score'] for e in history if e['event'] == 'trial'])
            self.assertTrue(all(set(e['params']['kernel_blocks']) <= {1, 3} for e in trials))
            screens = [e for e in events if e['event'] == 'g3_screen']
            self.assertEqual({i for e in screens for _, i, f, _ in e['directions'] if f.startswith('w1_')}, {1})
            admissions = [e for e in events if e['event'] == 'g4_admission']
            self.assertTrue(admissions)
            self.assertTrue(all(p['candidate'][1] in (1, 3) for e in admissions for p in e['probes']))
            np.testing.assert_array_equal(np.load(out/'y_predictions.npy'), np.load(control/'y_predictions.npy'))

    def test_end_to_end(self):
        for mode in ("m1", "m2", "m3", "m4a", "m4c", "s1", "s2", "s2b2", "b2", "b3"):
            experiment = mode in ("s1", "s2", "s2b2", "b2", "b3")
            strategy = "m4a" if experiment else mode
            options = dict(screening_strategy=mode, expansion_strategy="decoupled") if experiment else {}
            with self.subTest(strategy=mode), TemporaryDirectory() as directory:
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
                        cycles=2, cycle_evaluations=16, metric_strategy=strategy, **options,
                        wasserstein_channels={'x':2} if strategy in ('m3','m4c') else {})),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed')),
                    reporting=dict(kernel_alignment=dict(enabled=True, include_target=True)),
                    output=dict(directory=str(out)), verbosity=0))
                if mode == 'm4a':
                    from unittest.mock import patch

                    import torch
                    chol = torch.linalg.cholesky
                    calls = 0
                    def fail_twice(matrix):
                        nonlocal calls
                        calls += 1
                        if calls in (2, 291):
                            raise torch.linalg.LinAlgError("test failure")
                        return chol(matrix)
                    with patch("torch.linalg.cholesky", side_effect=fail_twice):
                        run(cfg)
                else:
                    run(cfg)
                events = [json.loads(line) for line in (out/'search_history.jsonl').read_text().splitlines()]
                screens = [e for e in events if e['event']=='g3_screen']
                limit = {"s1": 5, "s2": 8, "s2b2": 8}.get(mode, 3)
                self.assertTrue(screens and all(e["extra_metrics"] <= limit
                                                for e in screens))
                if experiment:
                    self.assertTrue(all(e['screening_strategy']==mode for e in screens))
                    self.assertTrue(all(e["metric_limit"] == limit for e in screens))
                    if mode in ("s2", "s2b2"):
                        keys = [(i, f) for _, i, f, _ in screens[0]["directions"]]
                        self.assertEqual(len(set(keys)) < len(keys), mode == "s2b2")
                    probes = [g for _, i, f, g in screens[0]['directions']
                              if i==0 and f=='mahalanobis:matern32']
                    self.assertEqual(len(probes), 3 if mode=="b3" else 1)
                names = {r[2] for r in screens[0]['directions']}
                if strategy in ('m4a', 'm4c'):
                    self.assertIn('mahalanobis:power:2.0', names)
                    self.assertIn('mahalanobis:matern32', names)
                    self.assertNotIn('l1:matern32', names)
                    for family in ('cosine:rbf','w1_2:rbf'):
                        self.assertEqual(family in names, strategy=='m4c')
                    if mode == 'm4a':
                        rejected = [e for e in events if e['event']=='g4_rejected']
                        self.assertEqual([e['method'] for e in rejected], ['sobol','adam'])
                        self.assertEqual(rejected[0]['fold'], 1)
                        end = next(e for e in events if e['event']=='g4_end')
                        self.assertEqual(end['objective_evaluations'],
                                         sum(e['event']=='trial' for e in events)+end['screens']+2)
                elif strategy == 'm3':
                    for metric in ('mahalanobis','cosine','w1_2'):
                        self.assertIn(metric+':rbf',names)
                elif strategy == 'm2':
                    self.assertIn('l1:matern32', names)
                else:
                    self.assertTrue(any(f.startswith('power:') and float(f[6:])<2
                        for e in events if e['event']=='trial' for f in e['params']['kernel_types']))
                self.assertTrue(np.isfinite(np.load(out/'y_predictions.npy')).all())
