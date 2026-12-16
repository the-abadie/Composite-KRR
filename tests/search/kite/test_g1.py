import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from composite_krr.config import KRRConfig, run


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class G1Tests(unittest.TestCase):
    def test_adjoint_and_exact_score(self):
        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.backends.torch_cache import TorchFoldDistanceCache
        from composite_krr.search.kite.objective import evaluate
        rng = np.random.default_rng(91)
        x = rng.normal(size=(20, 4))
        y = rng.normal(40, 12, size=(20, 1))
        scaler = StandardScaler().fit(y[:13])
        yt = scaler.transform(y[:13])
        distances = [cdist(x, x[:13], metric) for metric in ("sqeuclidean", "cityblock")]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            tensor = lambda a: torch.as_tensor(a, device=device)
            for panel in (4, 100):
                fold = TorchFoldDistanceCache(0, [pack_distances(tensor(d[:13]), panel) for d in distances],
                    [tensor(d[13:]) for d in distances], tensor(yt), y[13:], tensor(y[13:]), scaler)
                cache = SimpleNamespace(folds=[fold], n_components=2, kernel_types=["rbf", "laplacian"])
                p = np.r_[np.log([.03, .12, .26]), .3, .7]
                k = .3*np.exp(-.12*distances[0]) + .7*np.exp(-.26*distances[1])
                pred = scaler.inverse_transform(k[13:] @ np.linalg.solve(k[:13]+.03*np.eye(13), yt))
                errors, _, gradient = evaluate(cache, p)
                np.testing.assert_allclose(errors, np.abs(pred-y[13:]).mean(), rtol=1e-12)
                for step in np.eye(5)*1e-5:
                    diff = evaluate(cache, p+step, False)[1] - evaluate(cache, p-step, False)[1]
                    np.testing.assert_allclose(diff/2e-5, gradient @ step/1e-5, rtol=2e-6, atol=1e-8)
                p[-2:] = [0., 1.]
                _, loss, gradient = evaluate(cache, p)
                self.assertEqual(gradient[1], 0.)
                direction = np.r_[0., 0., 0., 1., -1.]
                diff = evaluate(cache, p+1e-7*direction, False)[1]-loss
                np.testing.assert_allclose(diff/1e-7, gradient @ direction, rtol=1e-4)

    def test_zero_weight_skips_forward_and_bandwidth_but_retains_weight_derivative(self):
        from unittest.mock import patch

        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.backends.torch_cache import TorchFoldDistanceCache
        from composite_krr.kernels.functions import radial_torch
        from composite_krr.search.kite.objective import evaluate
        from composite_krr.search.kite.refinement import deferred_gradient
        from composite_krr.search.profile import SearchProfile

        rng = np.random.default_rng(4)
        x, y = rng.normal(size=(18, 3)), rng.normal(size=(18, 1))
        scaler = StandardScaler().fit(y[:12])
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            def tensor(a):
                return torch.as_tensor(a, device=device)
            d = tensor(cdist(x, x[:12], 'sqeuclidean'))
            for panel in (4, 100):
                fold = TorchFoldDistanceCache(0, [pack_distances(d[:12], panel)]*3,
                    [d[12:]]*3, tensor(scaler.transform(y[:12])), y[12:], tensor(y[12:]), scaler)
                cache = SimpleNamespace(folds=[fold], n_components=3,
                                        kernel_types=['matern52', 'rbf', 'rbf'])
                p = np.r_[np.log([.02, .12, .26, .7]), 0., 1., 1e-16]
                profile = SearchProfile(d.device)
                with patch('composite_krr.backends.torch_prediction.radial_torch', wraps=radial_torch) as build, \
                     patch('composite_krr.search.kite.gradients._log_derivative', side_effect=AssertionError):
                    _, loss, grad = evaluate(cache, p, profile=profile)
                    self.assertEqual([c.args[2] for c in build.call_args_list],
                                     ['rbf', 'rbf']*2)
                    vectors = []
                    evaluate(cache, p, adjoints=vectors, defer_gradient=True, profile=profile)
                    actual = deferred_gradient(cache, p, vectors, profile=profile)
                np.testing.assert_allclose(actual, grad, atol=1e-12)
                self.assertEqual(grad[1], 0.)
                self.assertNotEqual(grad[4], 0.)
                direction = np.r_[np.zeros(4), 1., -1., 0.]
                diff = evaluate(cache, p+1e-7*direction, False)[1]-loss
                np.testing.assert_allclose(diff/1e-7, grad @ direction, rtol=1e-4, atol=1e-7)
                self.assertEqual(profile.summary()['terms'],
                                 dict(forward=8, forward_skipped=4, bandwidth=8, bandwidth_skipped=4))

    def test_pair(self):
        from composite_krr.search.kite.budget import SearchClock
        from composite_krr.search.kite.screening import PRUNE_WEIGHT

        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            np.save(root/'x.npy', x)
            np.save(root/'z.npy', x**2)
            np.save(root/'y.npy', x[:, 0] + x[:, 2]**2)
            records = []
            for arm in ("control", "g1", "g25", "g3", "g2"):
                out = root/arm/'seed_1'
                config = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id="x", path=str(root/'x.npy'), kernel="rbf"),
                                 dict(id="z", path=str(root/'z.npy'), kernel="laplacian")],
                    target=dict(path=str(root/'y.npy')), split=dict(mode="random", n_train=36, n_folds=3),
                    search=dict(paired_optimizer=arm, random=dict(stage1=100, stage2=50, stage3=10),
                                bayesian=dict(trials=12, rounds=1, batch_size=1)),
                    execution=dict(backend="pytorch", n_jobs=1, torch=dict(device="cpu"),
                                   distance_cache=dict(n_jobs=1, storage="device_packed")),
                    output=dict(directory=str(out)), verbosity=0))
                run(config)
                s = json.loads((out/'search_summary.json').read_text())
                records.append(s['settings']['search_timing'])
                self.assertAlmostEqual(s["selected"]["score"], s["best_score"])
                if arm == "g3":
                    self.assertEqual(s["selected"]["stage"], "G3")
                    # The journal keeps the full CV trial. The refit drops inactive terms.
                    trial = s["best_params"]
                    live = [i for i, weight in enumerate(trial["kernel_weights"]) if weight >= PRUNE_WEIGHT]
                    for key in ("kernel_blocks", "kernel_types", "gammas"):
                        self.assertEqual(s["selected"]["params"]["regressor__" + key],
                                         [trial[key][i] for i in live])
                    weights = np.array(trial["kernel_weights"])[live]
                    np.testing.assert_allclose(s["selected"]["params"]["regressor__kernel_weights"],
                                               weights / weights.sum(), rtol=1e-14)
                if arm in ("g2", "g25"):
                    self.assertEqual(s["selected"]["stage"], "G2.5" if arm == "g25" else "G2")
                    self.assertEqual(s["selected"]["params"]["regressor__kernel_types"],
                                     s["best_params"]["kernel_types"])
            for record in records[1:]:
                self.assertEqual(records[0]["seconds"], record["budget_seconds"])
            labelled = config.with_overrides({"template_preset": "staged-bayes"})
            self.assertEqual(SearchClock(labelled.spec).budget, records[0]["seconds"])
            with self.assertRaises(ValueError):
                SearchClock(config.with_overrides({"seed": 2}).spec)
            with self.assertRaises(ValueError):
                config.with_overrides({"target.normalization": "none"})
            trials = [r for r in map(json.loads, (out/'search_history.jsonl').read_text().splitlines())
                      if r['event'] == 'trial']
            self.assertEqual(sum(t['rung'] == 0 for t in trials), 96)
            self.assertTrue(any(t['rung'] == 4 for t in trials))
            for t in trials:
                w = t["params"]["kernel_weights"]
                self.assertAlmostEqual(sum(w), 1.)
                self.assertGreaterEqual(min(w), 0.)

    def test_target_adjoints_in_original_units(self):
        for norm, readout in [("standard", True), ("log_standard", False),
                              ("yeojohnson_bounded_standard", False),
                              ("yeojohnson_bounded_standard", True)]:
            with self.subTest(norm=norm, readout=readout):
                self.check_target_adjoint(norm, readout)

    def check_target_adjoint(self, norm, readout):
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.model_selection import cross_val_score

        from composite_krr.backends.torch_cache import distance_cache_to_pytorch
        from composite_krr.cv.cache import build_distance_cache
        from composite_krr.data.preprocessing import make_target_preprocessor
        from composite_krr.search.kite.objective import _fold_scale, evaluate
        from tests.data.test_target_readout import TargetReadoutTests
        data = TargetReadoutTests()
        data.setUp()
        est = data.estimator()
        if not readout:
            data.y = np.exp(data.geometry[:, 0])
            est = TransformedTargetRegressor(regressor=est.regressor)
        est.transformer = make_target_preprocessor(norm)
        raw = build_distance_cache(data.X, data.y, data.cv, names=est.regressor.names,
            kernel_types=est.regressor.kernel_types, normalizations=est.regressor.normalizations,
            target_transformer=est.transformer, target_readout=getattr(est, "readout", None), n_jobs=1)
        cache = distance_cache_to_pytorch(raw, device="cpu", dtype="float64")
        p = np.r_[np.log([.03, .2, .3]), .4, .6]
        for fold, (train, _) in zip(cache.folds, data.cv.split(data.X)):
            self.assertAlmostEqual(_fold_scale(fold), np.std(data.y[train]))
        eps = [1e-4, 2e-4, 3e-4]
        errors, _, gradient = evaluate(cache, p, epsilons=eps)
        expected = -cross_val_score(est, data.X, data.y, cv=data.cv, scoring="neg_mean_absolute_error")
        np.testing.assert_allclose(errors, expected, rtol=1e-9)
        for step in np.eye(5)*1e-5:
            diff = evaluate(cache, p+step, False, eps)[1] - evaluate(cache, p-step, False, eps)[1]
            np.testing.assert_allclose(diff/2e-5, gradient @ step/1e-5, rtol=2e-5, atol=2e-7)

    def test_adaptive_readout_run(self):
        from tests.data.test_target_readout import TargetReadoutTests
        data = TargetReadoutTests()
        data.setUp()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, values in [('composition', np.c_[data.size, data.counts]),
                                 ('geometry', data.geometry), ('y', data.y)]:
                np.save(root/f'{name}.npy', values)
            for arm in ('control', 'g1', 'g1_adaptive'):
                out = root/arm/'seed_1'
                cfg = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id=name, path=str(root/f'{name}.npy'), kernel=kernel)
                                 for name, kernel in [('composition','laplacian'),('geometry','rbf')]],
                    target=dict(path=str(root/'y.npy'), normalization='yeojohnson_bounded_standard',
                                yeojohnson_bounds=[0.,2.], readout=data.settings()),
                    split=dict(mode='random', n_train=24, n_folds=3),
                    search=dict(paired_optimizer=arm, random=dict(stage1=120, stage2=80, stage3=0),
                                bayesian=dict(trials=10, rounds=1, batch_size=1)),
                    reporting=dict(kernel_alignment=dict(enabled=True, include_target=True)),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed')),
                    output=dict(directory=str(out)), verbosity=0))
                run(cfg)
                metrics = json.loads((out/'run_metrics.json').read_text())
                self.assertAlmostEqual(metrics['mae'], np.abs(np.load(out/'y_predictions.npy')
                                                              - np.load(out/'y_true.npy')).mean())
                if arm == 'control':
                    before = (out/'target_readout_cv.json').read_bytes()
                    continue
                self.assertEqual(before, (out/'target_readout_cv.json').read_bytes())
                events = list(map(json.loads, (out/'search_history.jsonl').read_text().splitlines()))
                scale = next(e for e in events if e['event']=='g1_smoothing')
                raw_sd = np.array(scale['fold_training_sd'])
                eps = raw_sd*1e-4 if arm=='g1' else np.minimum(raw_sd*1e-6, np.array(scale['screen_fold_mae'])*.01)
                np.testing.assert_allclose(scale['refinement_epsilon'], eps)
                self.assertTrue(any(e.get('rung',0)>0 for e in events))
            with self.assertRaises(ValueError):
                cfg.with_overrides({'target.yeojohnson_bounds':[-1.,2.]})
