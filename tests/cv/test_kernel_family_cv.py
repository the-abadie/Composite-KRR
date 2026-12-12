"""The recorded family, CV objective and refit must describe the same estimator."""
import importlib.util
import unittest
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from composite_krr.search.orchestration import staged_random_search_cv
from tests.search import test_search_evidence as fixtures

ALL_FAMILIES = ["rbf", "laplacian", "matern32", "matern52", "rational_quadratic"]


class KernelFamilyTests(unittest.TestCase):
    def test_only_one_alternate_block_is_live_at_a_time(self):
        from composite_krr.cv.cache import build_distance_cache

        fixture = fixtures.SearchEvidenceTests()
        fixture.setUp()
        references = []
        built = []

        def track_cache(*args, **kwargs):
            # Before the next build, only the incumbent fold distances may survive.
            self.assertLessEqual(sum(ref() is not None for ref in references), 2 * 3)
            result = build_distance_cache(*args, **kwargs)
            built.append(result.names)
            references.extend(weakref.ref(array) for fold in result.folds for array in fold.train_distances)
            return result

        options = fixture.options() | dict(kernel_family_cv=True, n_trials_bayesian=28,
                                           kernel_family_candidates=ALL_FAMILIES)
        with patch("composite_krr.search.cache.build_distance_cache", new=track_cache):
            staged_random_search_cv(fixture.estimator(), fixture.X, fixture.y, **options)
        self.assertEqual(built, [["first", "second"], ["first"], ["second"]])

    def test_fold_scores_refit_and_budget(self):
        self.check_sweep(None, 2)
        self.check_sweep(ALL_FAMILIES, 8)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
    def test_torch_sweep_against_direct_numpy_refits(self):
        import torch
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            self.check_sweep(ALL_FAMILIES, 8, cached_scoring_backend="pytorch",
                             pytorch_device=device, pytorch_candidate_batch_size=3)

    def check_sweep(self, candidates, stages, **backend):
        case = fixtures.SearchEvidenceTests()
        case.setUp()
        options = case.options() | dict(kernel_family_cv=True, n_trials_bayesian=3 * stages + 4,
                                        kernel_family_candidates=candidates,
                                        bayesian_reuse_observations=True, refit=True, **backend)
        with TemporaryDirectory() as out:
            result = staged_random_search_cv(case.estimator(), case.X, case.y,
                                             search_output_dir=out, **options)
            events = fixtures.read_events(Path(out) / "search_history.jsonl")
        trials = [e for e in events if e["event"] == "trial"]
        self.assertEqual(len(trials), 13 + 3 * stages)
        self.assertEqual(len(result.family_stages), stages)
        for stage in result.family_stages:
            for idx, params in enumerate(stage.cv_results_["params"]):
                real = clone(case.estimator()).set_params(**params)
                expected = cross_val_score(real, case.X, case.y, cv=case.cv, scoring=options["scoring"])
                actual = [stage.cv_results_[f"split{i}_test_score"][idx] for i in range(3)]
                np.testing.assert_allclose(actual, expected, atol=1e-9)
        winner = clone(case.estimator()).set_params(**result.best_params_)
        expected = cross_val_score(winner, case.X, case.y, cv=case.cv, scoring=options["scoring"])
        self.assertAlmostEqual(result.best_score_, expected.mean(), places=9)
        self.assertAlmostEqual(result.best_score_, max(t["mean_score"] for t in trials), places=9)
        np.testing.assert_allclose(winner.fit(case.X, case.y).predict(case.X), result.best_estimator_.predict(case.X))


if __name__ == "__main__":
    unittest.main()
