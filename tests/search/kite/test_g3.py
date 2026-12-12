"""Check G3 activation derivatives, repeated descriptors and exact CV replay."""
import importlib.util
import json
import unittest
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from composite_krr.search.orchestration import staged_random_search_cv
from tests.search import test_search_evidence as fixtures


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class G3Tests(unittest.TestCase):
    def test_screening_scale_selection_and_shared_distances(self):
        from composite_krr.backends.torch_cache import TorchDistanceCache
        from composite_krr.search.kite.screening import _repeat_candidates, expand
        base = TorchDistanceCache([], ["x"], ["rbf"], [], [], [], "cpu", None)
        params = dict(alpha=.01, kernel_blocks=[0], kernel_types=["power:1.5"],
                      gammas=[1.], kernel_weights=[1.])
        # Both proposed scales improve, but only the better one should enter.
        for mode in ("b2", "b3"):
            events = []
            with patch("composite_krr.search.kite.objective.evaluate", return_value=(None, 1., np.zeros(4))), \
                 patch("composite_krr.search.kite.screening._gamma_centers_from_distance_cache", return_value=[1.]), \
                 patch("composite_krr.search.kite.screening._groups", return_value=[("l2", ["power:2.0", "matern32"])]), \
                 patch("composite_krr.search.kite.screening.slopes", side_effect=lambda s,i,c,v,b: [-g for f,g in c]):
                mix, blocks, point = expand(base, {}, params, "", [[.01, 100.]], None,
                    lambda: False, events, 1, None, strategy="m4a", screening=mode)
            self.assertEqual(blocks, [0,0,0])
            self.assertEqual(mix.kernel_types.count("power:1.5"), 2)
            self.assertEqual(len(events[0]["directions"]), 3 if mode == "b2" else 5)
            added = dict(zip(mix.kernel_types[1:], events[0]["added_gammas"]))
            self.assertEqual(added, {"power:1.5":10., "matern32":1. if mode == "b2" else 10.})
            np.testing.assert_allclose(np.exp(point[1:4]), [1., *events[0]["added_gammas"]])
            np.testing.assert_allclose(point[-3:], [1., 0., 0.])
        self.assertEqual(_repeat_candidates([(1., 1., "power:1.4"), (.2, 4., "power:1.8")], (.1,10.)), [])
        self.assertEqual(_repeat_candidates([(1., 1., "laplacian")], (1.,2.)), [("laplacian",2.)])

    def test_s1_extra_metric_limit(self):
        from composite_krr.backends.torch_cache import TorchDistanceCache
        from composite_krr.search.kite.screening import expand
        base = TorchDistanceCache([], list("abcdef"), ["rbf"]*6, [], [], [], "cpu", None)
        params = dict(alpha=.01, kernel_blocks=[0,1,2], kernel_types=["laplacian"]*3,
                      gammas=[1.]*3, kernel_weights=[1/3]*3)
        for mode, limit in ((None,3), ("s1",5)):
            extras = {(i,"l1"):base for i in range(3)}
            with patch("composite_krr.search.kite.objective.evaluate", return_value=(None, 1., np.zeros(7))), \
                 patch("composite_krr.search.kite.screening._gamma_centers_from_distance_cache", return_value=[1.]*6), \
                 patch("composite_krr.search.kite.screening._groups", return_value=[("l1", ["laplacian"])]), \
                 patch("composite_krr.search.kite.screening._stream_alternate", return_value=(1., [-1.])):
                _, blocks, _ = expand(base, extras, params, "", [[.01,100.]]*6, lambda *a:base,
                    lambda: False, [], 1, None, strategy="m4a", screening=mode)
            self.assertEqual(len(extras), limit)
            self.assertEqual(len(blocks), limit)

    def test_screen_frees_slot_and_allows_same_family_back(self):
        from composite_krr.backends.torch_cache import TorchDistanceCache
        from composite_krr.cv.memory import using
        from composite_krr.search.kite.screening import expand
        base = TorchDistanceCache([], list("abcd"), ["rbf"]*4, [], [], [], "cpu", None)
        params = dict(alpha=.01, kernel_blocks=np.repeat(np.arange(4), 4).tolist(),
                      kernel_types=["rbf", "matern32", "matern52", "rational_quadratic"]*4,
                      gammas=[.1]*16, kernel_weights=[(1-5e-13)/15]*15 + [5e-13])
        events, diag = [], {}
        with using(["active_set"]), patch("composite_krr.search.kite.screening.set_resident") as resident, \
                patch("composite_krr.search.kite.objective.evaluate", return_value=(None, 1., np.zeros(31))), \
                patch("composite_krr.search.kite.screening._gamma_centers_from_distance_cache", return_value=[.1]*4), \
                patch("composite_krr.search.kite.screening._stream_alternate", return_value=(.1, [1.])), \
                patch("composite_krr.search.kite.screening.slopes", return_value=[-1.]):
            mix, blocks, point = expand(base, {}, params, "", [[.01, 1.]]*4, None,
                lambda: False, events, 1, None, diagnostics=diag)
        self.assertEqual(events[0]["pruned"], 1)
        self.assertEqual(events[0]["pruned_mass"], 5e-13)
        self.assertEqual(events[0]["added"], [(3, "rational_quadratic")])
        self.assertFalse(diag["capacity"])
        self.assertEqual(len(blocks), 16)
        self.assertEqual(mix.kernel_types, params["kernel_types"])
        self.assertEqual(point[-1], 0.)
        np.testing.assert_allclose(point[-16:-1], 1/15, rtol=1e-15)
        # The other three profiles still use block 3's base distance.
        self.assertFalse(any(not call.args[-1] for call in resident.call_args_list))

    def test_screen_releases_only_unused_distances(self):
        from composite_krr.backends.torch_cache import TorchDistanceCache
        from composite_krr.cv.memory import using
        from composite_krr.search.kite.screening import expand
        base = TorchDistanceCache([], ["a", "b"], ["rbf"]*2, [], [], [], "cpu", None)
        extras = {(0, "l1"): base, (1, "l1"): base}
        params = dict(alpha=.01, kernel_blocks=[0, 0, 1, 1],
                      kernel_types=["rbf", "laplacian", "rbf", "laplacian"],
                      gammas=[.1]*4, kernel_weights=[.4, 0., 5e-13, .6-5e-13])
        with using(["active_set"]), patch("composite_krr.search.kite.screening.set_resident") as resident, \
                patch("composite_krr.search.kite.objective.evaluate", return_value=(None, 1., np.zeros(5))), \
                patch("composite_krr.search.kite.screening._gamma_centers_from_distance_cache", return_value=[.1]*2):
            mix, _, _ = expand(base, extras, params, "", [[.01, 1.]]*2, None,
                               lambda: True, [], 1, None)
        resident.assert_called_once_with(base, 1, False)
        self.assertEqual(list(extras), [(1, "l1")])
        self.assertEqual(mix.kernel_types, ["rbf", "laplacian"])

    def test_refit_compacts_winner_without_editing_cv_trial(self):
        case = fixtures.SearchEvidenceTests()
        case.setUp()
        estimator = case.estimator().set_params(regressor__kernel_products=[])
        opts = case.options() | dict(cached_scoring_backend="pytorch", pytorch_device="cpu",
                                     distance_cache_storage="device_packed", refit=True)
        winner = dict(regressor__alpha=.01, regressor__kernel_blocks=[1, 0, 1, 0],
                      regressor__kernel_types=["rbf", "laplacian", "matern32", "matern52"],
                      regressor__gammas=[.1, .2, .3, .4],
                      regressor__kernel_weights=[0., 1e-12, 5e-13, 1-1.5e-12])
        for arm, module in (("g3", "composite_krr.search.kite.multistart"), ("g4h20", "composite_krr.search.kite.optimization")):
            stage = SimpleNamespace(stage_name=arm, best_score_=-.1, best_params_=winner)
            clock = SimpleNamespace(arm=arm, start=lambda cache: None, finish=lambda journal: None)
            with TemporaryDirectory() as out, patch(module+".optimize", return_value=stage):
                fit = staged_random_search_cv(estimator, case.X, case.y, search_clock=clock,
                                              search_output_dir=out, **opts)
                summary = json.loads((Path(out)/"search_summary.json").read_text())
            self.assertEqual(summary["selected"]["params"], fit.best_params_)
            self.assertEqual(fit.stage1.best_params_["regressor__kernel_weights"][2], 5e-13)
            model = fit.best_estimator_.regressor_
            self.assertEqual(model.kernel_blocks, [0, 0])
            self.assertEqual(model.kernel_types, ["laplacian", "matern52"])
            self.assertEqual(model.gammas, [.2, .4])
            self.assertAlmostEqual(sum(model.kernel_weights), 1., places=15)
            self.assertGreaterEqual(model.kernel_weights[0], 1e-12)
            np.testing.assert_allclose(fit.best_estimator_.predict(case.X),
                clone(estimator).set_params(**fit.best_params_).fit(case.X, case.y).predict(case.X))

    def test_streamed_alternate_matches_resident_screen(self):
        from dataclasses import replace

        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.backends.torch_cache import (
            TorchDistanceCache,
            TorchFoldDistanceCache,
        )
        from composite_krr.kernels.bandwidth import _gamma_centers_from_distance_cache
        from composite_krr.search.kite.screening import _stream_alternate, slopes

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            folds, vectors, seen = [], [], []
            rng = np.random.default_rng(10)
            def tensor(x):
                return torch.as_tensor(x, device=device)
            for j, n in enumerate([8, 9, 9]):
                x = rng.normal(size=(13, 3)) * j
                d = tensor(cdist(x, x[:n], "sqeuclidean"))
                train = pack_distances(d[:n], 3) if j != 1 else d[:n]
                folds.append(TorchFoldDistanceCache(j, [train], [d[n:]], None, None, d[n:], None))
                vectors.append(tuple(tensor(rng.normal(size=k)) for k in (n, 13-n, n)))
            cache = TorchDistanceCache(folds, ["a"], ["rbf"], ["none"], [None], [False],
                                       device, torch.float64)
            def build(i, family, *, fold_index):
                seen.append(fold_index)
                return replace(cache, folds=[folds[fold_index]])
            bounds = (.001, 10.)
            families = ["matern32", "matern52", "rbf", "rational_quadratic"]
            gamma, = _gamma_centers_from_distance_cache(cache, [bounds])
            expected = slopes(cache, 0, [(f, gamma) for f in families], vectors, .1)
            actual, values = _stream_alternate(cache, build, 0, families, bounds, vectors, .1)
            self.assertEqual(seen, [0, 1, 2])
            self.assertEqual(actual, gamma)
            np.testing.assert_array_equal(values, expected)
            seen.clear()
            _, values = _stream_alternate(cache, build, 0, families, bounds, vectors, .1, True)
            from composite_krr.search.kite.screening import _candidates
            expected = slopes(cache, 0, _candidates(families, gamma, bounds, True), vectors, .1)
            self.assertEqual(seen, [0, 1, 2])
            np.testing.assert_array_equal(values, expected)

    def test_in_place_euclidean_preserves_arithmetic_except_identical_pairs(self):
        import torch

        from composite_krr.backends.torch_distances import (
            pairwise_cross_lp_distance_pytorch,
            pairwise_self_lp_distance_pytorch,
        )
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            x = torch.as_tensor(np.random.default_rng(12).normal(size=(35, 5)), device=device)
            for y in [x, x[:13]]:
                ref = ((x*x).sum(1)[:, None] + (y*y).sum(1)[None, :] - 2.*(x @ y.T)).clamp_min(0.)
                # Both y choices are prefixes of x, so matching rows are identical.
                ref.fill_diagonal_(0.)
                for squared in (True, False):
                    kwargs = dict(p=2, block_size=7, squared=squared, device=device, dtype=x.dtype)
                    expected = ref if squared else ref.sqrt()
                    if y is x:
                        actual = pairwise_self_lp_distance_pytorch(x, **kwargs)
                        if not squared:
                            expected.fill_diagonal_(0.)
                    else:
                        actual = pairwise_cross_lp_distance_pytorch(x, y, **kwargs)
                    self.assertTrue(torch.equal(actual, expected))

    def test_activation_slope(self):
        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.backends.torch_cache import (
            TorchDistanceCache,
            TorchFoldDistanceCache,
        )
        from composite_krr.search.kite.objective import evaluate
        from composite_krr.search.kite.screening import slopes, view
        rng = np.random.default_rng(4)
        x, y = rng.normal(size=(22, 4)), rng.normal(size=(22, 1))
        scaler = StandardScaler().fit(y[:15])
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            def tensor(a):
                return torch.as_tensor(a, device=device)
            dist = cdist(x, x[:15], "sqeuclidean")
            fold = TorchFoldDistanceCache(0, [pack_distances(tensor(dist[:15]), 4)],
                [tensor(dist[15:])], tensor(scaler.transform(y[:15])), y[15:], tensor(y[15:]), scaler)
            cache = TorchDistanceCache([fold], ["a"], ["rbf"], ["none"], [None], [False],
                                       device, torch.float64)
            vectors = []
            _, loss, grad = evaluate(cache, np.r_[np.log([.01, .03]), 1.], adjoints=vectors)
            candidates = [("matern32", .13), ("matern52", .7), ("rational_quadratic", .08)]
            with patch.object(torch.linalg, "cholesky", side_effect=AssertionError):
                d = slopes(cache, 0, candidates, vectors, grad[-1])
            for (family, gamma), slope in zip(candidates, d):
                mixed = view(cache, {}, [(0, "rbf"), (0, family)])
                step = 1e-7
                point = np.r_[np.log([.01, .03, gamma]), 1-step, step]
                diff = (evaluate(mixed, point, False)[1]-loss)/step
                np.testing.assert_allclose(slope, diff, rtol=2e-5, atol=1e-6)

    def test_search_and_replay(self):
        from composite_krr.reporting.alignment import analyze_kernel_alignment
        case = fixtures.SearchEvidenceTests()
        case.setUp()
        case.y = case.features[:, 0]
        estimator = case.estimator().set_params(regressor__kernel_products=[],
                                                 regressor__kernel_types=["laplacian", "laplacian"])
        opts = case.options() | dict(cached_scoring_backend="pytorch", pytorch_device="cpu",
                                     distance_cache_storage="device_packed", refit=True)
        clock = SimpleNamespace(arm="g3", budget=1.5, started=0.,
                                start=lambda cache: None, finish=lambda journal: None)
        ticks = count()
        with TemporaryDirectory() as out, patch("composite_krr.search.kite.multistart.perf_counter", side_effect=lambda: next(ticks)/1000):
            fit = staged_random_search_cv(estimator, case.X, case.y, search_clock=clock,
                                          search_output_dir=out, **opts)
            events = list(map(json.loads, (Path(out)/"search_history.jsonl").read_text().splitlines()))
        screens = [e for e in events if e["event"] == "g3_screen"]
        self.assertEqual(len(screens), 2)
        self.assertTrue(any(e["added"] for e in screens))
        trials = [r for r in events if r["event"] == "trial"]
        self.assertAlmostEqual(fit.best_score_, max(r["mean_score"] for r in trials))
        for rung in (3, 4):
            rows = [r for r in trials if r["rung"] == rung]
            for row in (rows[0], rows[-1]):
                p = row["params"]
                self.assertLessEqual(len(p["kernel_blocks"]), 16)
                self.assertAlmostEqual(sum(p["kernel_weights"]), 1.)
                oracle = clone(estimator).set_params(**{"regressor__"+k:v for k,v in p.items()})
                scores = cross_val_score(oracle, case.X, case.y, scoring=opts["scoring"], cv=case.cv)
                np.testing.assert_allclose(scores, row["split_scores"], atol=1e-8)
        mixed = next(r["params"] for r in trials if len(r["params"]["kernel_blocks"]) > 2)
        model = clone(estimator).set_params(**{"regressor__"+k:v for k,v in mixed.items()})
        model.fit(case.X, case.y)
        report = analyze_kernel_alignment(model, case.X)
        self.assertEqual(len(report["terms"]), len(mixed["kernel_blocks"]))
        self.assertEqual(len(set(report["labels"])), len(report["terms"]))

    def test_single_survivor_keeps_original_index(self):
        case = fixtures.SearchEvidenceTests()
        case.setUp()
        case.X[:, 0] = [case.X[0, 0]] * len(case.X)
        est = case.estimator().set_params(regressor__kernel_products=[])
        opts = case.options() | dict(cached_scoring_backend="pytorch", pytorch_device="cpu",
                                     distance_cache_storage="device_packed", refit=True)
        clock = SimpleNamespace(arm="g3", budget=1.5, started=0.,
                                start=lambda cache: None, finish=lambda journal: None)
        ticks = count()
        with TemporaryDirectory() as out, patch("composite_krr.search.kite.multistart.perf_counter", side_effect=lambda: next(ticks)/1000):
            fit = staged_random_search_cv(est, case.X, case.y, search_clock=clock,
                                          search_output_dir=out, **opts)
            events = list(map(json.loads, (Path(out)/"search_history.jsonl").read_text().splitlines()))
        self.assertEqual(set(fit.best_params_["regressor__kernel_blocks"]), {1})
        self.assertEqual({i for e in events if e["event"] == "g3_screen"
                          for _, i, _, _ in e["directions"]}, {1})
        oracle = clone(est).set_params(**fit.best_params_)
        scores = cross_val_score(oracle, case.X, case.y, scoring=opts["scoring"], cv=case.cv)
        self.assertAlmostEqual(fit.best_score_, scores.mean())

    def test_repeated_descriptor_saved_prediction(self):
        from composite_krr.config import KRRConfig
        from composite_krr.estimators.saved_model import SavedExactModel
        case = fixtures.SearchEvidenceTests()
        case.setUp()
        spec = KRRConfig.from_mapping(dict(
            descriptors=[dict(id="first", path="a.npy"), dict(id="second", path="b.npy")],
            target=dict(path="y.npy"), split=dict(mode="random", n_train=20),
            search=dict(paired_optimizer="g3"),
            execution=dict(backend="pytorch", n_jobs=1, torch=dict(device="cpu"),
                           distance_cache=dict(n_jobs=1, storage="device_packed")),
            output=dict(directory="out"))).spec
        params = dict(kernel_blocks=[1, 0, 1, 1], kernel_types=["matern32", "laplacian", "rbf", "matern32"],
                      kernel_weights=[.2, .5, .2, .1], gammas=[.1, .05, .4, 1.], alpha=.03)
        est = case.estimator().set_params(regressor__kernel_products=[],
            **{"regressor__"+k:v for k,v in params.items()})
        est.fit(case.X[:20], case.y[:20])
        blocks = [np.stack(column) for column in case.X.T]
        from sklearn.metrics.pairwise import laplacian_kernel, rbf_kernel
        scaled = [StandardScaler().fit(b[:20]).transform(b) for b in blocks]
        from composite_krr.kernels.functions import pairwise_kernel
        k = .5 * laplacian_kernel(scaled[0], gamma=.05) + .2 * rbf_kernel(scaled[1], gamma=.4)
        k += .2 * pairwise_kernel(scaled[1], metric="matern32", gamma=.1)
        k += .1 * pairwise_kernel(scaled[1], metric="matern32", gamma=1.)
        y = case.y[:20]
        pred = y.mean() + k[20:, :20] @ np.linalg.solve(k[:20, :20]+.03*np.eye(20), y-y.mean())
        np.testing.assert_allclose(est.predict(case.X[20:]), pred, atol=1e-9)
        for backend in ("numpy", "pytorch"):
            restored = SavedExactModel(spec, [b[:20] for b in blocks], y, est.regressor_.model_.dual_coef_,
                params["gammas"], params["kernel_weights"], params["alpha"], backend=backend,
                kernel_types=params["kernel_types"], kernel_blocks=params["kernel_blocks"])
            np.testing.assert_allclose(restored.predict([b[20:] for b in blocks]), pred, atol=1e-9)
