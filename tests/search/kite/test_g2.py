"""Check all radial adjoints and replay family selection against independent CV fits."""
import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from composite_krr.search.orchestration import staged_random_search_cv
from tests.search import test_search_evidence as fixtures

FAMILIES = ["rbf", "laplacian", "matern32", "matern52", "rational_quadratic"]


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class G2Tests(unittest.TestCase):
    def test_mixed_kernel_gradient(self):
        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.backends.torch_cache import TorchFoldDistanceCache
        from composite_krr.search.kite.objective import evaluate
        rng = np.random.default_rng(32)
        x = rng.normal(size=(22, 3))
        x[2] = x[1]
        y = rng.normal(size=(22, 1))
        scaler = StandardScaler().fit(y[:15])
        distances = [cdist(x, x[:15], "cityblock" if k == "laplacian" else "sqeuclidean")
                     for k in FAMILIES]
        p = np.r_[np.log([.04, .2, .08, .15, .05, .3]), .1, .2, .3, .25, .15]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            tensor = lambda a: torch.as_tensor(a, device=device)
            for panel in (4, 100):
                fold = TorchFoldDistanceCache(0, [pack_distances(tensor(d[:15]), panel) for d in distances],
                    [tensor(d[15:]) for d in distances], tensor(scaler.transform(y[:15])),
                    y[15:], tensor(y[15:]), scaler)
                cache = SimpleNamespace(folds=[fold], n_components=5, kernel_types=FAMILIES)
                _, _, gradient = evaluate(cache, p)
                for step in np.eye(len(p))*1e-5:
                    diff = evaluate(cache, p+step, False)[1] - evaluate(cache, p-step, False)[1]
                    np.testing.assert_allclose(diff/2e-5, gradient @ step/1e-5, rtol=2e-5, atol=1e-8)

    def test_family_sweep_and_refit(self):
        self.check_sweep("g2")

    def test_delayed_competition_and_refit(self):
        self.check_sweep("g25", contest_case=True)

    def test_delayed_keeps_unbeaten_default(self):
        self.check_sweep("g25")

    def check_sweep(self, arm, contest_case=False):
        from unittest.mock import patch
        case = fixtures.SearchEvidenceTests()
        case.setUp()
        estimator = case.estimator().set_params(regressor__kernel_products=[])
        initial = ["laplacian", "laplacian"] if contest_case else ["rbf", "laplacian"]
        estimator.set_params(regressor__kernel_types=initial)
        if contest_case:
            case.y = case.features[:, 0]
        opts = case.options() | dict(cached_scoring_backend="pytorch", pytorch_device="cpu",
                                     distance_cache_storage="device_packed", refit=True)
        clock = SimpleNamespace(arm=arm, budget=2., start=lambda cache: None, finish=lambda journal: None)
        # Deterministic time units, independent of machine speed and Torch initialization.
        from itertools import count
        ticks = count()
        clock.started = 0.
        with TemporaryDirectory() as out, patch("composite_krr.search.kite.multistart.perf_counter", side_effect=lambda: next(ticks)/1000):
            fit = staged_random_search_cv(estimator, case.X, case.y, search_clock=clock,
                                          search_output_dir=out, **opts)
            events = list(map(json.loads, (Path(out)/"search_history.jsonl").read_text().splitlines()))
        trials = [r for r in events if r["event"]=="trial"]
        flips = [r for r in trials if r["rung"]==-1]
        self.assertEqual(len(flips), 16)
        self.assertEqual(sum(r["rung"]==0 for r in trials), 96)
        chosen = next(r for r in events if r["event"]=="kernel_family_selected")
        self.assertEqual(chosen["completed_blocks"], 2)
        for i, start in enumerate(initial):
            families = {r["params"]["kernel_types"][i] for r in flips
                        if r["family_block"] == estimator.regressor.names[i]}
            self.assertEqual(families, set(FAMILIES)-{start})
        checks = flips + [next(r for r in trials if r["rung"]>0)]
        if arm == "g25":
            before = trials[:trials.index(flips[0])]
            self.assertEqual({r["rung"] for r in before}, {0, 1, 2})
            anchor = max(before, key=lambda r: r["mean_score"])
            for r in flips:
                np.testing.assert_allclose(r["params"]["kernel_weights"], anchor["params"]["kernel_weights"])
                self.assertAlmostEqual(r["params"]["alpha"], anchor["params"]["alpha"])
            final = next(r for r in trials if r["rung"] == 4)
            if not contest_case:
                self.assertFalse(any(r["rung"] == 3 for r in trials))
                self.assertEqual(final["params"]["kernel_types"], initial)
            else:
                contest = next(r for r in events if r["event"] == "family_competition")
                sides = {tuple(r["params"]["kernel_types"]): r for r in trials if r["rung"] == 3}
                self.assertEqual(set(sides), {tuple(initial), tuple(chosen["kernel_types"])})
                self.assertEqual(len(sides), 2)
                checks.extend(sides.values())
                self.assertEqual(final["params"]["kernel_types"], contest["kernel_types"])
                self.assertAlmostEqual(-final["mean_score"], min(contest["default_mae"], contest["alternate_mae"]))
            checks.append(final)
        for row in checks:
            oracle = clone(estimator).set_params(**{"regressor__"+k:v for k,v in row["params"].items()})
            scores = cross_val_score(oracle, case.X, case.y, scoring=opts["scoring"], cv=case.cv)
            np.testing.assert_allclose(scores, row["split_scores"], atol=1e-8)
        self.assertAlmostEqual(fit.best_score_, max(r["mean_score"] for r in trials))
        self.assertEqual(fit.best_estimator_.regressor_.kernel_types, fit.best_params_["regressor__kernel_types"])
        np.testing.assert_allclose(fit.best_estimator_.predict(case.X),
            clone(estimator).set_params(**fit.best_params_).fit(case.X, case.y).predict(case.X))
