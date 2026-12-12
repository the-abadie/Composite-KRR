import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from composite_krr.backends.packed_distances import direct_packed, packed_sample
from composite_krr.config import KRRConfig, run
from composite_krr.cv.memory import enabled, set_resident, slabs, using

OPTIONS = ["active_set", "stream_validation", "tiled"]


class MemoryDefaultsTests(unittest.TestCase):
    def test_resolved_policy_and_explicit_opt_out(self):
        cfg = KRRConfig.from_mapping(dict(
            descriptors=[dict(id="x", path="x.npy", kernel="rbf")],
            target=dict(path="y.npy", normalization="standard"),
            split=dict(mode="random", n_train=36, n_folds=3),
            execution=dict(backend="pytorch", distance_cache=dict(storage="device_packed")),
            output=dict(directory="out")))
        key = "execution.distance_cache.memory_options"
        self.assertNotIn("memory_options", cfg.spec.execution.distance_cache.model_dump())
        g4 = cfg.with_overrides({"search.paired_optimizer": "g4h20", "search.g4_budget": {}})
        for opts, expected in [(None, ["active_set"]), ([], []), (["tiled"], ["tiled"])]:
            case = g4 if opts is None else g4.with_overrides({key: opts})
            frozen = json.loads(case.resolved().canonical_json())
            self.assertEqual(frozen["execution"]["distance_cache"]["memory_options"], expected)
            self.assertEqual(KRRConfig.from_mapping(frozen).spec.execution.distance_cache.memory_options, expected)
        self.assertNotEqual(g4.sha256(), g4.with_overrides({key: []}).sha256())
        with self.assertRaises(ValueError):
            cfg.with_overrides({key: ["active_set"]})


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class MemoryTests(unittest.TestCase):
    def test_validation_budget_counts_aliases_once_and_restores_after_pruning(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch

        from composite_krr.cv.memory import balance_validation
        gpu = torch.device("cuda:0")
        def matrix(device):
            return SimpleNamespace(device=device, nbytes=100, to=matrix)
        fold = SimpleNamespace(train_distances=[matrix(gpu), matrix(gpu)],
                               validation_train_distances=[matrix(gpu), matrix(gpu)],
                               y_train_transformed=matrix(gpu))
        base = SimpleNamespace(folds=[fold])
        with using(["active_set"], True, resident_cache_gib=300 / 2**30) as policy, patch(
                "composite_krr.cv.memory.validation_host", side_effect=lambda m: matrix(torch.device("cpu"))):
            balance_validation([(base, 0), (base, 1), (base, 1)])
            self.assertEqual([v.device.type for v in fold.validation_train_distances], ["cpu", "cuda"])
            balance_validation([(base, 0)])
            self.assertEqual(fold.validation_train_distances[0].device, gpu)
            self.assertEqual(policy.counters["validation_offloaded_bytes"], 100)
            self.assertEqual(policy.counters["validation_restored_bytes"], 100)

    def test_diagonal_panels_use_lower_triangle(self):
        from unittest.mock import patch

        import torch
        raw = torch.arange(49, dtype=torch.float64).reshape(7, 7)
        with patch('composite_krr.backends.torch_distances._euclidean_squared',
                   side_effect=[raw[:4, :4].clone(), raw[4:, :].clone()]):
            packed = direct_packed(np.ones((7, 2)), p=2, squared=True, block_size=4,
                                   dtype='float64', device='cpu', panel_size=4)
        self.assertTrue(torch.equal(packed.dense(), raw.tril(-1) + raw.tril(-1).T))

    def test_direct_pack_and_median(self):
        import torch
        from scipy.spatial.distance import cdist

        from composite_krr.kernels.bandwidth import _positive_finite_median
        x = np.random.default_rng(12).normal(size=(37, 9))
        x[29] = x[1]
        x[27] = x[0] + 1e-12
        for p, squared, metric in [(1, False, "cityblock"), (2, True, "sqeuclidean")]:
            d = direct_packed(x, p=p, squared=squared, block_size=7, dtype="float64",
                              device="cpu", panel_size=8)
            expected = d.dense()
            np.testing.assert_allclose(expected, cdist(x, x, metric), atol=1e-13)
            for limit in (3, 41, 169, 2000):
                stride = int(np.ceil(len(x)**2/limit))
                self.assertTrue(torch.equal(packed_sample(d, limit), expected.flatten()[::stride]))
                with using(["tiled"]):
                    self.assertEqual(_positive_finite_median(d, max_values=limit),
                                     _positive_finite_median(expected, max_values=limit))

    def test_stream_and_restore(self):
        from types import SimpleNamespace

        import torch
        for device in ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []):
            m = torch.arange(209, dtype=torch.float64).view(19, 11)
            if device != "cpu":
                m = m.pin_memory()
            f = SimpleNamespace(train_distances=[m.to(device)], validation_train_distances=[m],
                                y_train_transformed=torch.ones(1, device=device))
            base = SimpleNamespace(folds=[f])
            with using(OPTIONS, True):
                set_resident(base, 0, False)
                self.assertEqual(f.train_distances[0].device.type, "cpu")
                set_resident(base, 0, True)
                self.assertEqual(f.train_distances[0].device, torch.device(device))
                self.assertTrue(torch.equal(f.train_distances[0].cpu(), m))
                self.assertIs(f.validation_train_distances[0], m)
                copies = [v.clone() for a, v in slabs(m, torch.device(device), 46)]
                self.assertTrue(torch.equal(torch.cat(copies).cpu(), m))
            self.assertFalse(enabled("tiled"))

    def test_contractions(self):
        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.search.kite.gradients import _contract
        rng = np.random.default_rng(3)
        raw = torch.tensor(rng.normal(size=(27, 5)))
        d = torch.cdist(raw, raw, compute_mode="donot_use_mm_for_euclid_dist").square()
        names = ["power:1.5", "matern32", "matern52", "rational_quadratic", "rbf", "laplacian"]
        for mat in [pack_distances(d, 6), d[:17]]:
            args = ([mat]*6, raw[:mat.shape[0], 0], raw[:, 2], [.1]*6, [0., .2,.2,.2,.2,.2], names)
            for kw in [dict(weights_only=True), dict(zero=[True]+[False]*5), {}]:
                expected = _contract(*args, **kw)
                with using(OPTIONS):
                    torch.testing.assert_close(_contract(*args, **kw), expected, atol=1e-11, rtol=1e-11)

    def test_matched_g4(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            x = np.random.default_rng(7).normal(size=(45, 4))
            for key, a in (("x", x), ("z", x[:, :2]**2), ("y", np.sin(x[:, 0]) + .5*x[:, 1])):
                np.save(root/f"{key}.npy", a)
            compact = ["active_set", "float32_storage"]
            for opts in [[], *([k] for k in OPTIONS), OPTIONS, compact,
                         compact + ["fp64_prior"], compact + ["fp64_retry"], compact + ["fp64_finish"]]:
                out = root/("run_"+"_".join(opts))/'g4h20'/'seed_1'
                cfg = KRRConfig.from_mapping(dict(seed=12,
                    descriptors=[dict(id=k, path=str(root/f'{k}.npy'), kernel=f)
                                 for k, f in [('x', 'rbf'), ('z', 'laplacian')]],
                    target=dict(path=str(root/'y.npy'), normalization='standard'),
                    split=dict(mode='random', n_train=36, n_folds=3),
                    search=dict(paired_optimizer='g4h20', g4_budget=dict(starts=2, initial_evaluations=8,
                        cycles=2, cycle_evaluations=10, metric_strategy="m4a")),
                    execution=dict(backend='pytorch', n_jobs=1, torch=dict(device='cpu'),
                                   distance_cache=dict(n_jobs=1, storage='device_packed', memory_options=opts)),
                    reporting=dict(memory_profile=True, search_profile=True),
                    output=dict(directory=str(out)), verbosity=0))
                if "fp64_retry" in opts:
                    from unittest.mock import patch

                    import torch
                    chol = torch.linalg.cholesky
                    calls = 0

                    def fail_middle_fold(matrix):
                        nonlocal calls
                        calls += 1
                        # First Sobol point, then first local gradient after 96 Sobol points.
                        if calls in (2, 96*3+2+2):
                            raise torch.linalg.LinAlgError("forced compact failure")
                        return chol(matrix)

                    with patch("torch.linalg.cholesky", side_effect=fail_middle_fold):
                        run(cfg)
                else:
                    run(cfg)
                events = [json.loads(line) for line in (out/"search_history.jsonl").read_text().splitlines()]
                trials = [e for e in events if e["event"] == "trial"]
                if not opts:
                    starts = [e["params"] for e in trials[:96]]
                if "fp64_prior" in opts:
                    self.assertEqual(starts, [e["params"] for e in trials[:96]])
                if "fp64_retry" in opts:
                    self.assertEqual([e["fold"] for e in events if e["event"] == "g4_fp64_recovered"], [1, 1])
                    self.assertFalse(any(e["event"] == "g4_rejected" for e in events))
                if "fp64_finish" in opts:
                    summary = json.loads((out/"search_summary.json").read_text())
                    final = [e for e in trials if e["stage"].endswith("_FP64")]
                    self.assertTrue(1 <= len(final) <= 10)
                    self.assertEqual(summary["selected"]["score"], max(e["mean_score"] for e in final))
                    self.assertEqual(summary["best_trial"], max(final, key=lambda e: e["mean_score"])["trial"])
                r = json.loads((out/'run_metrics.json').read_text())
                self.assertEqual(r["runtime"]["cv_memory"]["options"], sorted(opts))
                y = np.load(out/'y_predictions.npy')
                if not opts:
                    control = y
                elif "float32_storage" in opts:
                    self.assertTrue(np.isfinite(y).all())
                    self.assertEqual(r["runtime"]["cv_memory"]["initial_estimate"]["resident_bytes"],
                                     2 * 3 * (24*24 + 24*12) * 4)
                else:
                    np.testing.assert_allclose(y, control, atol=1e-7, rtol=1e-7)

    def test_eviction_and_interval_high_water(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import torch

        from composite_krr.cv.memory import finish, mark

        class Distance:
            nbytes = 96
            dtype = torch.float64

            def __init__(self, device):
                self.device = device

            def to(self, *, device, dtype):
                assert dtype == self.dtype
                return Distance(device)

        gpu = torch.device("cuda:0")
        f = SimpleNamespace(train_distances=[Distance(gpu)], validation_train_distances=[Distance(gpu)],
                            y_train_transformed=Distance(gpu))
        base = SimpleNamespace(folds=[f])
        cuda = Mock()
        cuda.mem_get_info.return_value = (300, 500)
        cuda.max_memory_allocated.side_effect = [200, 100]
        cuda.max_memory_reserved.side_effect = [230, 320]
        runtime = {"gpus": [{"index": 0, "peak_allocated_bytes": 100}]}
        with using(["active_set"], True, gpu), patch.object(torch, "cuda", cuda):
            mark("refit")
            set_resident(base, 0, False)
            self.assertEqual(f.train_distances[0].device.type, "cpu")
            set_resident(base, 0, True)
            self.assertEqual(f.validation_train_distances[0].device, gpu)
            finish(runtime)
        self.assertEqual(runtime["gpus"][0]["peak_allocated_bytes"], 200)
        self.assertEqual(runtime["gpus"][0]["peak_reserved_bytes"], 320)
        self.assertEqual(runtime["cv_memory"]["counters"], {"evicted_bytes": 192, "restored_bytes": 192})
