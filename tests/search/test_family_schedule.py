"""Exercise the full schedules on small exact problems with independent CV refits."""
import importlib.util
import unittest
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from composite_krr.cv.cache import build_distance_cache
from composite_krr.kernels.families import changed_blocks
from composite_krr.reporting.history import combined_random_search_history
from composite_krr.search.orchestration import staged_random_search_cv
from tests.cv.test_kernel_family_cv import ALL_FAMILIES
from tests.search import test_search_evidence as fixtures


class ScheduleTests(unittest.TestCase):
    def test_changed_blocks(self):
        before = dict(kernel_weights=[.2, .3, .5], gammas=[1, 1, 1])
        after = dict(kernel_weights=[.01, .4, .59], gammas=[1, 2, .1])
        self.assertEqual(changed_blocks(before, after, "", 2), [0, 2])

    def test_full_schedules(self):
        for mode, first, revisit, broad, local, rounds in [
            ("alternating", 80, 4, 200, 200, [40, 40, 37, 37]),
            ("alternating", 150, None, 150, 100, [75, 75, 61, 61]),
            ("multistart", 50, None, 200, 150, [50, 50, 36, 36]),
        ]:
            with self.subTest(first=first):
                self.check(mode, first, revisit, broad, local, rounds)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
    def test_torch_multistart(self):
        import torch
        self.check("multistart", 50, None, 200, 150, [50, 50, 36, 36],
                   cached_scoring_backend="pytorch", pytorch_device="cuda:0" if torch.cuda.is_available() else "cpu")

    def check(self, mode, first, revisit, broad, local, rounds, **backend):
        f = fixtures.SearchEvidenceTests()
        f.setUp()
        X = np.empty((len(f.X), 8), dtype=object)
        for i in range(8):
            X[:, i] = list(np.roll(f.features, i, axis=0))
        model = f.estimator().set_params(regressor__kernel_products=[], regressor__names=list("abcdefgh"),
                                         regressor__normalizations=["standard"] * 8,
                                         regressor__kernel_types=["rbf", "laplacian"] * 4)
        opts = f.options() | dict(n_components=8, n_iter_stage1=broad, n_iter_stage2=local,
            n_iter_stage3=0, n_trials_bayesian=650-broad-local, bayesian_rounds=4, bayesian_batch_size=1,
            kernel_family_cv=True, kernel_family_candidates=ALL_FAMILIES, bayesian_reuse_observations=True,
            family_schedule=dict(mode=mode, first_trials=first, revisit_blocks=revisit), refit=True, **backend)
        refs = []

        def tracked(*args, **kwargs):
            self.assertLessEqual(sum(r() is not None for r in refs), 8 * 3)
            cache = build_distance_cache(*args, **kwargs)
            refs.extend(weakref.ref(d) for fold in cache.folds for d in fold.train_distances)
            return cache

        with TemporaryDirectory() as out, patch("composite_krr.search.cache.build_distance_cache", tracked):
            result = staged_random_search_cv(model, X, f.y, search_output_dir=out, **opts)
            events = fixtures.read_events(Path(out) / "search_history.jsonl")
        trials = [e for e in events if e["event"] == "trial"]
        passes = [e for e in events if e["event"] == "kernel_family_selected"]
        self.assertEqual([len(e["blocks"]) for e in passes], [8, revisit or 8])
        self.assertEqual(len(trials), 650)
        self.assertEqual([len(r.search_history_) for r in result.bayesian_stage.round_results_], rounds)
        history = combined_random_search_history(result.ordered_stages)
        np.testing.assert_allclose([t["mean_score"] for t in trials], [t["mean_test_score"] for t in history])
        if mode == "multistart":
            starts, = [e["stage1_trials"] for e in events if e["event"] == "diverse_starts"]
            self.assertEqual(len(set(starts)), 3)
            self.assertEqual(starts[0], result.stage1.best_index_ + 1)
            self.assertEqual([len(s.search_history_) for s in result.stages[1:4]], [50]*3)
        winner = clone(model).set_params(**result.best_params_)
        expected = cross_val_score(winner, X, f.y, cv=f.cv, scoring=opts["scoring"])
        self.assertAlmostEqual(expected.mean(), max(t["mean_score"] for t in trials), places=8)
        self.assertAlmostEqual(expected.mean(), result.best_score_, places=8)
        np.testing.assert_allclose(winner.fit(X, f.y).predict(X), result.best_estimator_.predict(X))
        for trial in trials[broad+local::17]:
            real = clone(model).set_params(**{"regressor__"+k: v for k,v in trial["params"].items()})
            np.testing.assert_allclose(cross_val_score(real, X, f.y, cv=f.cv, scoring=opts["scoring"]),
                                       trial["split_scores"], atol=1e-8)
