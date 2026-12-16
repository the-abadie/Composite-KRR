"""Regressions for overflow in the original-unit KITE objective."""
import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from sklearn.model_selection import KFold

from composite_krr.backends.torch_cache import distance_cache_to_pytorch
from composite_krr.config.schema import G4Budget
from composite_krr.cv.cache import build_distance_cache
from composite_krr.data.preprocessing import make_target_preprocessor
from composite_krr.search.evidence import SearchJournal
from composite_krr.search.kite import multistart, optimization
from composite_krr.search.kite.objective import evaluate
from composite_krr.search.kite.refinement import Local, deferred_gradient
from composite_krr.search.kite.trials import Search


def fixture(norm="log_standard", sign=1):
    # Close training descriptors with different labels drive extrapolation.
    feature = np.array([-1., -.999, 1., 1.5, 0., .2])[:, None]
    target = np.array([0., 3., 0., 0., 0., 0.]) * sign
    if norm == "log_standard":
        target += 1.
    raw = build_distance_cache(feature, target, KFold(3), names=["x"], kernel_types=["rbf"],
                               normalizations=["standard"], n_jobs=1,
                               target_transformer=make_target_preprocessor(norm))
    return distance_cache_to_pytorch(raw, device="cpu", dtype="float64")


def clock(arm):
    return SimpleNamespace(arm=arm, started=perf_counter(), limits=G4Budget(), budget=10.)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class LossTests(unittest.TestCase):
    def test_sobol_extrapolation(self):
        for norm, sign in [("log_standard", 1), ("yeojohnson_bounded_standard", 1),
                           ("yeojohnson_bounded_standard", -1)]:
            with self.subTest(norm=norm, sign=sign):
                cache = fixture(norm, sign)
                if norm != "log_standard":
                    self.assertEqual(cache.folds[-1].target_transformer.lambdas_[0], 1 - sign)
                point = np.r_[np.log([5.13001337e-8, .887758893]), 1.]
                errors, loss, gradient = evaluate(cache, point)
                self.assertGreater(max(errors), 1e220)
                self.assertAlmostEqual(loss / errors.mean(), 1.)
                self.assertTrue(np.isfinite(gradient).all())
                self.assertGreater(np.max(np.abs(gradient)), 1e220)
                vectors = []
                deferred = evaluate(cache, point, adjoints=vectors, defer_gradient=True)
                np.testing.assert_array_equal(deferred[0], errors)
                self.assertEqual(deferred[1], loss)
                np.testing.assert_allclose(deferred_gradient(cache, point, vectors), gradient,
                                           rtol=1e-8, atol=1e-9)

    def test_invalid_search(self):
        bounds = (1e-4, 1.)
        for arm, module in [("g4h20", optimization), ("g1", multistart)]:
            with self.subTest(arm=arm), TemporaryDirectory() as directory:
                cache = fixture()
                cache.folds[-1].target_transformer.named_steps["scaler"].mean_[0] = 900.
                journal = SearchJournal(directory, settings={})
                with self.assertRaisesRegex(FloatingPointError, "No valid"), journal:
                    module.optimize(cache, bounds, [bounds], [bounds], 1, "", journal, clock(arm))
                rows = list(map(json.loads, Path(journal.history).read_text().splitlines()))
                rejects = [r for r in rows if r["event"].endswith("_rejected")]
                self.assertEqual(len(rejects), 96)
                self.assertEqual(rejects[-1]["objective_evaluations"], 96)
                self.assertTrue(all(r["fold"] == 2 and r["reason"] for r in rejects))
                self.assertIsNone(journal.best_trial)
                self.assertEqual(journal.n_trials, 0)
                self.assertEqual(rows[-1]["status"], "failed")

    def test_rejected_local_trial(self):
        bounds = (1e-9, 1.)
        with TemporaryDirectory() as directory:
            cache = fixture()
            journal = SearchJournal(directory, settings={})
            search = Search(cache, bounds, [bounds], [bounds], "", journal, clock("g4h20"))
            point = np.r_[np.log([.03, .887758893]), 1.]
            search.trial(cache, [0], point, 0, 0, "sobol")
            incumbent = search.best.best_params_
            local = Local(search, cache, [0], point, 0, 0, 2)
            bad = point.copy()
            bad[:2] = np.log([1e-9, .1])
            self.assertTrue(np.isfinite(local.value(bad)))
            self.assertTrue(np.isfinite(local.jac(bad)).all())
            self.assertFalse(local.vectors)
            self.assertEqual(local.evals, 1)
            self.assertEqual(search.counts()["objective_evaluations"], 2)
            self.assertEqual(search.rejected, 1)
            self.assertIs(search.best.best_params_, incumbent)
            self.assertEqual(journal.best_trial, 1)
            self.assertTrue(np.isfinite(local.jac(point)).all())
            self.assertEqual(local.evals, 2)

    def test_loss_and_adjoint_against_reference(self):
        import math

        import torch

        from composite_krr.search.kite.objective import _fold_loss

        for errors, slopes, eps in [
            ([0., -1e-19, 1e-18], [1., 3., 2.], 1e-4),
            ([0., -.2, 4.5], [1., 3., 2.], 1e-4),
            ([-1e231, 1e231], [1e230, 1e230], 1e-4),
            ([1e308, -1e308], [1., 2.], 1e-4),
            ([1e200, -1e200], [1e200, 1e200], 1e200),
            ([1e-200, -1e-200], [1., 2.], 1e-200),
            ([1e120], [1e210], 1.),
        ]:
            with self.subTest(errors=errors):
                error = torch.tensor(errors, dtype=torch.float64)
                mae, loss, g = _fold_loss(error, eps, error.new_tensor(slopes))
                n = len(errors)
                ratios = [e / math.hypot(e, eps) for e in errors]
                expected = sum(e / n * r / (1 + eps / math.hypot(e, eps))
                               for e, r in zip(errors, ratios))
                np.testing.assert_allclose(mae, sum(abs(e) / n for e in errors), rtol=1e-14, atol=0)
                np.testing.assert_allclose(loss, expected, rtol=1e-14, atol=0)
                np.testing.assert_allclose(g, [r * s / n for r, s in zip(ratios, slopes)], rtol=1e-14, atol=0)

    def test_extreme_trial_is_scored_and_can_be_beaten(self):
        bounds = (1e-9, 1.)
        with TemporaryDirectory() as directory, np.errstate(over="raise"):
            cache = fixture()
            journal = SearchJournal(directory, settings={})
            search = Search(cache, bounds, [bounds], [bounds], "", journal, clock("g4h20"))
            point = np.r_[np.log([5.13001337e-8, .887758893]), 1.]
            search.trial(cache, [0], point, 0, 0, "sobol")
            self.assertEqual(journal.best_trial, 1)
            self.assertTrue(np.isfinite(search.best.cv_results_["std_test_score"][0]))
            first = json.loads(journal.history.read_text().splitlines()[-1])
            self.assertGreater(first["std_score"], 1e220)
            point[0] = np.log(.03)
            search.trial(cache, [0], point, 1, 0, "sobol")
            self.assertEqual(journal.best_trial, 2)
            self.assertEqual(search.rejected, 0)

    def test_invalid_deferred_contraction_never_becomes_incumbent(self):
        from unittest.mock import patch

        import torch

        from composite_krr.search.kite.refinement import TrialVectors

        bounds = (1e-9, 1.)
        with TemporaryDirectory() as directory:
            cache = fixture()
            journal = SearchJournal(directory, settings={})
            search = Search(cache, bounds, [bounds], [bounds], "", journal, clock("g4h20"))
            point = np.r_[np.log([5.13001337e-8, .887758893]), 1.]
            vectors = TrialVectors()
            with patch("composite_krr.search.kite.objective._contract",
                       side_effect=lambda *args, **kwargs: torch.full((2,), float("inf"))):
                search.trial(cache, [0], point, 0, 0, "adam", vectors)
            self.assertEqual(search.rejected, 1)
            self.assertIsNone(journal.best_trial)
            self.assertFalse(vectors)
            self.assertIn("gradient", json.loads(journal.history.read_text().splitlines()[-1])["reason"])
            search.trial(cache, [0], point, 0, 0, "adam", vectors)
            self.assertEqual(journal.best_trial, 1)
            self.assertTrue(np.isfinite(vectors.exact_gradient).all())
