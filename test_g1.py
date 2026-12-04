import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from run_config import KRRConfig, run


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class G1Tests(unittest.TestCase):
    def test_adjoint_and_exact_score(self):
        import torch
        from g1 import evaluate
        from composite_krr.packed_distances import pack_distances
        from pytorch_backend import TorchFoldDistanceCache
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

    def test_pair(self):
        from g1 import SearchClock
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            np.save(root/'x.npy', x)
            np.save(root/'z.npy', x**2)
            np.save(root/'y.npy', x[:, 0] + x[:, 2]**2)
            records = []
            for arm in ("control", "g1"):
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
            self.assertEqual(records[0]["seconds"], records[1]["budget_seconds"])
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
