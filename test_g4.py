import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from run_config import KRRConfig, run


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class G4Tests(unittest.TestCase):
    def test_stationarity(self):
        from g4 import converged, residual
        bounds = np.array([[-2., 2.]])
        x = np.array([-2., 1., 0.])
        self.assertEqual(residual(x, np.array([2., 1., 2.]), bounds), 0.)
        self.assertGreater(residual(x, np.array([2., 2., 1.]), bounds), .1)
        self.assertTrue(converged(0., 0., [0., .0001]))
        for args in [(0., None, [0., 0.]), (0., -.1, [0., 0.]), (.01, 0., [0., 0.]),
                     (0., 0., [0.]), (0., 0., [.002, 0.])]:
            self.assertFalse(converged(*args))

    def test_deferred(self):
        from g1 import evaluate
        from g4 import deferred_gradient
        from test_target_readout import TargetReadoutTests
        from pytorch_backend import distance_cache_to_pytorch
        data = TargetReadoutTests()
        data.setUp()
        cache = distance_cache_to_pytorch(data.cache(data.estimator()), device='cpu', dtype='float64')
        p = np.r_[np.log([.03, .2, .3]), .4, .6]
        vectors = []
        expected = evaluate(cache, p)
        actual = evaluate(cache, p, adjoints=vectors, defer_gradient=True)
        np.testing.assert_allclose(actual[0], expected[0])
        np.testing.assert_allclose(deferred_gradient(cache, p, vectors), expected[2], atol=1e-11)

    def test_search(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            np.save(root/'x.npy', x)
            np.save(root/'z.npy', x**2)
            np.save(root/'y.npy', np.exp(x[:, 0] + x[:, 2]**2/4))
            screens = []
            for arm in ('g4s',):
                out = root/arm/'seed_1'
                cfg = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id="x", path=str(root/'x.npy'), kernel="rbf"),
                                 dict(id="z", path=str(root/'z.npy'), kernel="laplacian")],
                    target=dict(path=str(root/'y.npy'), normalization='log_standard'),
                    split=dict(mode="random", n_train=36, n_folds=3),
                    search=dict(paired_optimizer=arm, g4_budget=dict(starts=2, initial_evaluations=12,
                                                                    cycles=2, cycle_evaluations=16)),
                    execution=dict(backend="pytorch", n_jobs=1, torch=dict(device="cpu"),
                                   distance_cache=dict(n_jobs=1, storage="device_packed")),
                    reporting=dict(kernel_alignment=dict(enabled=True, include_target=True)),
                    output=dict(directory=str(out)), verbosity=0))
                run(cfg)
                events = list(map(json.loads, (out/'search_history.jsonl').read_text().splitlines()))
                trials = [r for r in events if r['event']=='trial']
                screens.append([r['params'] for r in trials[:96]])
                self.assertEqual(screens[0], screens[-1])
                end = next(r for r in events if r['event']=='g4_end')
                self.assertEqual(end['objective_evaluations'], len(trials)+3)
                self.assertLessEqual(end['objective_evaluations'], 155)
                self.assertEqual(end['gradient_evaluations'], 3+sum(t['event']=='g4_gradient' for t in events))
                for trial in trials:
                    weights = trial['params']['kernel_weights']
                    self.assertAlmostEqual(sum(weights), 1.)
                    self.assertGreaterEqual(min(weights), 0.)
                s = json.loads((out/'search_summary.json').read_text())
                self.assertAlmostEqual(s['selected']['score'], max(t['mean_score'] for t in trials))
                self.assertAlmostEqual(-s['best_score'], json.loads((out/'run_metrics.json').read_text())['cv_mae'])
