"""The recorded family, CV objective and refit must describe the same estimator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

import test_search_evidence as fixtures
from search_random import staged_random_search_cv


class KernelFamilyTests(unittest.TestCase):
    def test_only_one_alternate_block_is_live_at_a_time(self):
        from kernel_cache import build_distance_cache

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

        options = fixture.options() | dict(kernel_family_cv=True, n_trials_bayesian=10)
        with patch("search_random.build_distance_cache", new=track_cache):
            staged_random_search_cv(fixture.estimator(), fixture.X, fixture.y, **options)
        self.assertEqual(built, [["first", "second"], ["first"], ["second"]])

    def test_fold_scores_refit_and_budget(self):
        case = fixtures.SearchEvidenceTests()
        case.setUp()
        options = case.options() | dict(kernel_family_cv=True, n_trials_bayesian=10,
                                        bayesian_reuse_observations=True, refit=True)
        with TemporaryDirectory() as out:
            result = staged_random_search_cv(case.estimator(), case.X, case.y,
                                             search_output_dir=out, **options)
            events = fixtures.read_events(Path(out) / "search_history.jsonl")
        trials = [e for e in events if e["event"] == "trial"]
        self.assertEqual(len(trials), 19)
        self.assertEqual(len(result.family_stages), 2)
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
