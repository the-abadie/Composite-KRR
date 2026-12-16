import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from composite_krr.config import KRRConfig
from composite_krr.cv.scoring import (
    cache_with_task_coupling,
    score_estimator_params_from_cache,
)
from composite_krr.cv.target_scoring import make_target_scorer
from composite_krr.estimators import CompositeKRREstimator, CompositeNystromKRREstimator
from composite_krr.estimators.saved_model import SavedExactModel
from composite_krr.kernels.task import fit_task_kernel
from composite_krr.search.cache import (
    _maybe_build_distance_cache,
    _maybe_build_nystrom_distance_cache,
)
from composite_krr.search.orchestration import staged_random_search_cv
from main import main


class TaskKernelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(127)
        self.x = rng.normal(size=(40, 2))
        self.X = np.empty((40, 1), dtype=object)
        self.X[:, 0] = list(self.x)
        signal = np.sin(self.x[:, 0])
        self.y = np.column_stack((signal + rng.normal(0, .15, 40), -2 * signal + 9))

    def estimator(self, kind, strength, backend="numpy"):
        options = dict(alpha=.4, gammas=[.3], compute_dtype="float64", backend=backend,
                       pytorch_device="cpu", task_coupling=strength, names=["x"])
        if kind == "exact":
            return CompositeKRREstimator(**options)
        return CompositeNystromKRREstimator(**options, n_landmarks=100, landmark_selection="first")

    def check_reference_solve(self, backend):
        y = self.y[:25] - self.y[:25].mean(axis=0)
        gram = rbf_kernel(self.x[:25], gamma=.3)
        cross = rbf_kernel(self.x[25:], self.x[:25], gamma=.3)
        for strength in (0., .6, 1.):
            B = (1 - strength) * np.eye(2) + strength * np.corrcoef(y.T)
            system = np.kron(gram, B) + .4 * np.eye(y.size)
            expected = (np.kron(cross, B) @ np.linalg.solve(system, y.ravel())).reshape(-1, 2)
            for kind in ("exact", "nystrom"):
                with self.subTest(kind=kind, backend=backend, strength=strength):
                    reg = self.estimator(kind, strength, backend).fit(self.X[:25], y)
                    prediction = reg.predict(self.X[25:])
                    np.testing.assert_allclose(prediction, expected, atol=1e-8)
                    shuffled = y.copy()
                    shuffled[:, 1] = shuffled[::-1, 1]
                    other = reg.fit(self.X[:25], shuffled).predict(self.X[25:])
                    if strength:
                        self.assertGreater(np.max(abs(other[:, 0] - prediction[:, 0])), 1e-4)
                    else:
                        np.testing.assert_allclose(other[:, 0], prediction[:, 0], atol=1e-12)

    def test_numpy_matches_full_kronecker_solve(self):
        self.check_reference_solve("numpy")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch unavailable")
    def test_torch_matches_full_kronecker_solve(self):
        self.check_reference_solve("pytorch")

    def test_full_coupling_handles_singular_and_constant_targets(self):
        x = self.y[:, 0]
        y = np.column_stack((x, -x, np.full(len(x), .1)))
        B = fit_task_kernel(y, 1.)
        np.testing.assert_allclose(B, [[1, -1, 0], [-1, 1, 0], [0, 0, 1]], atol=1e-14)
        prediction = self.estimator("exact", 1.).fit(self.X, y).predict(self.X)
        np.testing.assert_allclose(prediction[:, 0], -prediction[:, 1], atol=1e-12)
        self.assertTrue(np.isfinite(prediction).all())

    def check_cache(self, backend):
        cv = KFold(3, shuffle=True, random_state=7)
        scorer = make_target_scorer("neg_mean_absolute_error", "transformed")
        for kind, build in [("exact", _maybe_build_distance_cache), ("nystrom", _maybe_build_nystrom_distance_cache)]:
            estimator = TransformedTargetRegressor(regressor=self.estimator(kind, 0., backend),
                                                   transformer=StandardScaler())
            kwargs = dict(n_components=1, block_size=8, dtype="float64", n_jobs=1, memory_fraction=.8)
            cache = build(estimator, self.X, self.y, cv, **kwargs)
            changed = self.y.copy()
            train, val = next(cv.split(self.X))
            changed[val, 1] = -999
            altered = build(estimator, self.X, changed, cv, **kwargs)
            B = cache_with_task_coupling(cache, .75).folds[0].task_kernel
            np.testing.assert_allclose(B, .75*np.corrcoef(self.y[train].T) + .25*np.eye(2))
            np.testing.assert_array_equal(B, cache_with_task_coupling(altered, .75).folds[0].task_kernel)
            params = {"regressor__task_coupling": .75}
            direct = cross_val_score(clone(estimator).set_params(**params), self.X, self.y, cv=cv, scoring=scorer)
            actual = score_estimator_params_from_cache(estimator, params, cache, scoring=scorer,
                                                       backend=backend, pytorch_device="cpu")
            np.testing.assert_allclose(actual, direct, atol=1e-8)

    def test_numpy_cached_matches_uncached_and_excludes_validation_labels(self):
        self.check_cache("numpy")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch unavailable")
    def test_torch_cached_matches_uncached_and_excludes_validation_labels(self):
        self.check_cache("pytorch")

    def test_uncached_and_cached_grid_choose_zero_on_tied_folds(self):
        y = np.zeros_like(self.y)
        for cached in (False, True):
            result = staged_random_search_cv(
                self.estimator("exact", 0.), self.X, y, task_couplings=[1., 0., .5],
                n_components=1, alpha_bounds=(.1, 1.), gamma_bounds=(.1, 1.),
                n_iter_stage1=1, n_iter_stage2=1, n_iter_stage3=0, n_trials_bayesian=0,
                scoring="neg_mean_absolute_error", cv=KFold(3), random_state=1,
                n_jobs=1, distance_cache_n_jobs=1, use_distance_cache=cached,
            )
            self.assertEqual(result.best_params_["task_coupling"], 0.)
            self.assertEqual(result.best_score_, 0.)
            np.testing.assert_array_equal(result.best_estimator_.predict(self.X), y)

    def test_configuration_round_trip_and_invalid_strengths(self):
        data = {"descriptors": [{"id": "x", "path": "x.npy"}], "target": {"path": "y.npy"},
                "split": {"mode": "random", "n_train": 10}, "output": {"directory": "out"}}
        original = KRRConfig.from_mapping(data)
        old_document = original.spec.model_dump(mode="json")
        del old_document["model"]["mtl_mode"], old_document["search"]["task_couplings"]
        self.assertEqual(original.canonical_json(), json.dumps(old_document, sort_keys=True, indent=2) + "\n")
        coupled = original.with_overrides({"model.mtl_mode": "coupled"})
        self.assertEqual(KRRConfig.from_mapping(json.loads(coupled.canonical_json())).sha256(), coupled.sha256())
        self.assertNotEqual(coupled.sha256(), original.sha256())
        for grid in [[], [.1], [0., 0.], [0., -.5], [0., 1.01], [0., float("nan")]]:
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                coupled.with_overrides({"search.task_couplings": grid})

    def test_cli_switch_refit_and_saved_predictions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / "x.npy", self.x)
            np.save(root / "y.npy", self.y)
            data = {"seed": 12, "descriptors": [{"id": "x", "path": "x.npy"}],
                    "target": {"path": "y.npy", "name": ["first", "second"]},
                    "split": {"mode": "random", "n_train": 30, "n_folds": 3},
                    "search": {"random": {"stage1": 1, "stage2": 1, "stage3": 0},
                               "bayesian": {"trials": 0}, "target_space": "transformed",
                               "alpha_bounds": [1., 1.1], "gamma_bounds": [.2, .21],
                               "task_couplings": [1., 0., .5]},
                    "execution": {"n_jobs": 1, "distance_cache": {"n_jobs": 1}},
                    "output": {"directory": "out"}}
            path = root / "run.json"
            path.write_text(json.dumps(data))
            self.assertEqual(KRRConfig.load(path).spec.model.mtl_mode, "shared_kernel")
            self.assertEqual(main(["--config", str(path), "--mtl-mode", "coupled"]), 0)
            out = root / "out"
            spec = KRRConfig.load(out / "resolved_config.json").spec
            metrics = json.loads((out / "run_metrics.json").read_text())
            self.assertEqual(metrics["search_config"]["task_couplings"], [1., 0., .5])
            params = metrics["best_params"]
            strength = params["regressor__task_coupling"]
            self.assertGreater(strength, 0.)
            records = [json.loads(line) for line in (out / "search_history.jsonl").read_text().splitlines()]
            trials = [e for e in records if e["event"] == "trial" and e["stage"] == "Task coupling"]
            self.assertEqual([e["params"]["task_coupling"] for e in trials], [0., .5, 1.])
            best = max(trials, key=lambda e: e["mean_score"])
            np.testing.assert_allclose(-np.array(best["split_scores"]), metrics["cv_fold_errors"])
            self.assertEqual(strength, best["params"]["task_coupling"])
            train = np.load(out / "fold_val_idx.npy")
            test = np.load(out / "test_idx.npy")
            B = (1-strength)*np.eye(2) + strength*np.corrcoef(self.y[train].T)
            np.testing.assert_allclose(metrics["multi_target"]["task_kernel"], B)
            restored = SavedExactModel(spec, [self.x[train]], self.y[train], np.load(out/"sample_weights.npy"),
                                       np.load(out/"gammas.npy"), np.load(out/"kernel_weights.npy"),
                                       np.load(out/"alpha.npy"))
            np.testing.assert_allclose(restored.predict([self.x[test]]), np.load(out/"y_predictions.npy"), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
