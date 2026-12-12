"""Behavior tests against explicit kernel formulas; Torch is an optional extra."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from composite_krr.config import KRRConfig, template
from composite_krr.cv.cache import build_distance_cache
from composite_krr.cv.nystrom_cache import build_nystrom_distance_cache
from composite_krr.cv.prediction import composite_kernel_from_distances
from composite_krr.cv.scoring import (
    resolve_candidate_hyperparameter_arrays,
    score_candidates_from_cache,
)
from composite_krr.estimators import CompositeKRREstimator, CompositeNystromKRREstimator
from composite_krr.kernels.mixing import resolve_kernel_products
from composite_krr.search.orchestration import staged_random_search_cv
from tests import ROOT

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


def sample_matrix(blocks):
    X = np.empty((len(blocks[0]), len(blocks)), dtype=object)
    for i, block in enumerate(blocks):
        X[:, i] = list(block)
    return X


def explicit_kernel(left, right, types, gammas, weights, products):
    bases = [pairwise_kernels(a, b, metric=k, gamma=g)
             for a, b, k, g in zip(left, right, types, gammas)]
    terms = bases + [np.prod([bases[i] for i in indices], axis=0) for indices in products]
    return sum(weight * term for weight, term in zip(weights, terms))


class ProductKernelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.blocks = [rng.normal(size=(18, d)) for d in (3, 2, 4, 1)]
        self.X = sample_matrix(self.blocks)
        self.y = np.column_stack((np.sin(self.blocks[0][:, 0]), self.blocks[1][:, 0] ** 2))
        self.types = ["rbf", "laplacian", "rbf", "laplacian"]
        self.gammas = [0.15, 0.4, 0.2, 0.6]
        self.products = [[0, 1], [2, 3], [0, 0], [0, 1, 2]]
        self.weights = [0.0, 0.2, 0.3, 0.0, 0.7, 0.4, 0.1, 0.8]
        self.cv = KFold(3, shuffle=True, random_state=9)

    def estimator(self, kind="exact", **kwargs):
        options = dict(alpha=0.2, gammas=self.gammas, kernel_weights=self.weights,
                       kernel_types=self.types, kernel_products=self.products,
                       names=["a", "b", "c", "d"], normalizations="none", compute_dtype="float64")
        options.update(kwargs)
        if kind == "nystrom":
            return CompositeNystromKRREstimator(**options, n_landmarks=18,
                                               landmark_selection="first", batch_size=5)
        return CompositeKRREstimator(**options, pytorch_predict_batch_size=4)

    def cache(self, kind="exact", products=None, normalized=False):
        options = dict(names=["a", "b", "c", "d"], kernel_types=self.types,
                       kernel_products=self.products if products is None else products,
                       normalizations=["standard" if normalized else "none"] * 4,
                       target_transformer=StandardScaler() if normalized else None, n_jobs=1)
        if kind == "nystrom":
            return build_nystrom_distance_cache(self.X, self.y, self.cv, **options,
                    n_landmarks=18, landmark_selection="first", batch_size=5,
                    eigenvalue_floor=1e-12)
        return build_distance_cache(self.X, self.y, self.cv, **options)

    def test_exact_and_full_landmark_predictions_match_explicit_solve(self):
        for kind in ("exact", "nystrom"):
            for dtype in ("float32", "float64"):
                for multioutput in (False, True):
                    with self.subTest(kind=kind, dtype=dtype, multioutput=multioutput):
                        train = [b[:12] for b in self.blocks]
                        test = [b[12:] for b in self.blocks]
                        y = self.y[:12] if multioutput else self.y[:12, 0]
                        estimator = clone(self.estimator(kind, compute_dtype=dtype)).fit(self.X[:12], y)
                        K = explicit_kernel(train, train, self.types, self.gammas, self.weights, self.products)
                        C = explicit_kernel(test, train, self.types, self.gammas, self.weights, self.products)
                        expected = C @ np.linalg.solve(K + 0.2 * np.eye(12), y)
                        actual = estimator.predict(self.X[12:])
                        self.assertEqual(actual.shape, expected.shape)
                        assert_allclose(actual, expected, atol=3e-5 if dtype == "float32" else 1e-11)

    def test_cached_assembly_writes_output_without_mutating_distances(self):
        for dtype in (np.float32, np.float64):
            distances = [cdist(b[:7], b[7:], metric="sqeuclidean" if k == "rbf" else "cityblock").astype(dtype)
                         for b, k in zip(self.blocks, self.types)]
            originals = [d.copy() for d in distances]
            out = np.empty_like(distances[0])
            actual = composite_kernel_from_distances(distances, gammas=self.gammas,
                    weights=self.weights, kernel_types=self.types, kernel_products=self.products, out=out)
            self.assertIs(actual, out)
            self.assertEqual(actual.dtype, dtype)
            expected = explicit_kernel([b[:7] for b in self.blocks], [b[7:] for b in self.blocks],
                                       self.types, self.gammas, self.weights, self.products)
            assert_allclose(actual, expected, atol=2e-7 if dtype == np.float32 else 1e-14)
            for old, new in zip(originals, distances):
                assert_array_equal(old, new)

    def test_cached_cv_matches_fold_fitted_preprocessing(self):
        for kind in ("exact", "nystrom"):
            with self.subTest(kind=kind):
                estimator = TransformedTargetRegressor(
                    regressor=self.estimator(kind, normalizations="standard", normalize_kernel_weights=True),
                    transformer=StandardScaler())
                cache = self.cache(kind, normalized=True)
                plain_cache = self.cache(kind, products=[], normalized=True)
                self.assertEqual(cache.nbytes, plain_cache.nbytes)
                candidates = [{}, {"regressor__gammas": [0.2] * 4,
                                    "regressor__kernel_weights": [0.0] * 4 + [1.0] * 4}]
                a, g, w = resolve_candidate_hyperparameter_arrays(estimator, candidates, cache)
                self.assertEqual(g.shape, (2, 4))
                self.assertEqual(w.shape, (2, 8))
                assert_allclose(w.sum(axis=1), 1.0)
                expected = np.array([cross_val_score(clone(estimator).set_params(**p), self.X, self.y,
                        cv=self.cv, scoring="neg_mean_absolute_error") for p in candidates])
                for n_jobs in (1, 2):
                    actual = score_candidates_from_cache(alphas=a, gammas=g, weights=w, cache=cache,
                            scoring="neg_mean_absolute_error", n_jobs=n_jobs)
                    assert_allclose(actual, expected, atol=1e-11)
                for fold in cache.folds:
                    self.assertEqual(len(fold.train_distances), 4)

    def test_additive_default_is_unchanged(self):
        for kind in ("exact", "nystrom"):
            est = self.estimator(kind, kernel_products=None, kernel_weights=self.weights[:4])
            est.fit(self.X[:12], self.y[:12])
            K = explicit_kernel([b[:12] for b in self.blocks], [b[:12] for b in self.blocks],
                                self.types, self.gammas, self.weights[:4], [])
            C = explicit_kernel([b[12:] for b in self.blocks], [b[:12] for b in self.blocks],
                                self.types, self.gammas, self.weights[:4], [])
            assert_allclose(est.predict(self.X[12:]), C @ np.linalg.solve(K + 0.2 * np.eye(12), self.y[:12]), atol=1e-11)

    def test_rejects_invalid_products_weights_and_cache_layout(self):
        for products in ("0*1", [0, 1], [[0]], [[0, 4]], [[-1, 1]], [[True, 1]],
                         [[0.0, 1]], [[0, 1], [1, 0]]):
            with self.subTest(products=products), self.assertRaises(ValueError):
                resolve_kernel_products(products, 4)
        for kind in ("exact", "nystrom"):
            for weights in ([1.0] * 4, [np.nan] * 8, [-1.0] * 8, [np.inf] * 8):
                with self.subTest(kind=kind, weights=weights), self.assertRaises(ValueError):
                    self.estimator(kind, kernel_weights=weights).fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "layout"):
            resolve_candidate_hyperparameter_arrays(self.estimator(), [{"kernel_products": [[0, 2]]}], self.cache())

    def test_staged_search_tunes_one_weight_per_term(self):
        for kind, cached, bayes_batch in (("exact", True, 1), ("exact", False, 1),
                                          ("nystrom", True, 2), ("nystrom", False, 1)):
            with self.subTest(kind=kind, cached=cached, bayes_batch=bayes_batch):
                estimator = TransformedTargetRegressor(regressor=self.estimator(kind), transformer=StandardScaler())
                result = staged_random_search_cv(estimator, self.X, self.y, n_components=4,
                    alpha_bounds=(0.01, 1), gamma_bounds=(0.02, 1), n_iter_stage1=2,
                    n_iter_stage2=2, n_iter_stage3=2, n_trials_bayesian=2,
                    scoring="neg_mean_absolute_error", cv=self.cv, random_state=2, n_jobs=1,
                    use_distance_cache=cached, distance_cache_n_jobs=1, prefix="regressor__",
                    bayesian_batch_size=bayes_batch)
                self.assertEqual(len(result.best_params_["regressor__gammas"]), 4)
                self.assertEqual(len(result.best_params_["regressor__kernel_weights"]), 8)
                self.assertTrue(np.all(np.isfinite(result.best_estimator_.predict(self.X))))
                for stage in result.stages:
                    for params in stage.cv_results_["params"]:
                        if "regressor__kernel_weights" in params:
                            self.assertEqual(len(params["regressor__kernel_weights"]), 8)
                self.assertIn("kernel_weight_logit_7", result.bayesian_stage.study.best_trial.params)
                self.assertNotIn("gamma_4", result.bayesian_stage.study.best_trial.params)

    def test_validated_config_round_trip(self):
        values = template(legacy=True)
        values.update(X_NAMES=["a", "b"], X_PATHS=["a.npy", "b.npy"],
                      X_NORMS=["none", "none"], KRR_KERNEL_PRODUCTS=[[0, 1]])
        config = KRRConfig.from_mapping(values)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text(config.canonical_json())
            self.assertEqual(config.sha256(), KRRConfig.load(path).sha256())
        values["KRR_KERNEL_PRODUCTS"] = [[0, 2]]
        with self.assertRaises(ValueError):
            KRRConfig.from_mapping(values)

    def test_single_descriptor_square_has_two_search_weights(self):
        estimator = CompositeKRREstimator(compute_dtype="float64", kernel_products=[[0, 0]])
        result = staged_random_search_cv(estimator, self.X[:, :1], self.y, n_components=1,
            alpha_bounds=(0.1, 1), gamma_bounds=(0.1, 1), n_iter_stage1=1,
            n_iter_stage2=1, n_iter_stage3=1, n_trials_bayesian=2,
            scoring="neg_mean_absolute_error", cv=self.cv, random_state=2,
            n_jobs=1, distance_cache_n_jobs=1)
        self.assertEqual(len(result.best_params_["gammas"]), 1)
        self.assertEqual(len(result.best_params_["kernel_weights"]), 2)
        self.assertIn("kernel_weight_logit_1", result.bayesian_stage.study.best_trial.params)

    def test_descriptor_ablation_keeps_only_surviving_products(self):
        from composite_krr.reporting.contributions import _fit_component_subset

        result = _fit_component_subset([1, 2, 3], label="test drop descriptor 0", X=self.X, y=self.y,
            component_names=["a", "b", "c", "d"], kernel_types=self.types,
            kernel_products=self.products, normalizations=["none"] * 4,
            pca_components=[None] * 4, pca_whiten=[False] * 4,
            target_normalization="none", compute_dtype="float64",
            scoring="neg_mean_absolute_error", cv=self.cv, krr_backend="exact", nystrom_kwargs={},
            search_kwargs=dict(alpha_bounds=(0.1, 1), gamma_bounds=(0.1, 1),
                               n_iter_stage1=1, n_iter_stage2=1, n_iter_stage3=0,
                               random_state=1, n_jobs=1, distance_cache_n_jobs=1,
                               prefix="regressor__"))
        reg = result.best_estimator_.regressor_
        self.assertEqual(reg.kernel_products_, ((1, 2),))
        K = explicit_kernel(self.blocks[1:], self.blocks[1:], self.types[1:], reg.gammas_,
                            reg.kernel_weights_, [[1, 2]])
        expected = K @ np.linalg.solve(K + reg.alpha * np.eye(len(self.X)), self.y)
        assert_allclose(result.best_estimator_.predict(self.X[:, 1:]), expected, atol=1e-12)

    def test_cli_saves_product_model_for_each_backend(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            for index in range(2):
                np.save(work / f"x{index}.npy", self.blocks[index])
            np.save(work / "y.npy", self.y[:, 0])
            for backend in ("exact", "nystrom"):
                with self.subTest(backend=backend):
                    values = template(legacy=True)
                    values.update(X_PATHS=[str(work / "x0.npy"), str(work / "x1.npy")],
                        X_NAMES=["a", "b"], X_NORMS=["none", "none"], Y_PATH=str(work / "y.npy"),
                        OUTPUT_DIR=str(work / backend), N_SAMPLES=len(self.X), N_KFOLD=2,
                        KRR_BACKEND=backend, KRR_KERNEL=["rbf", "laplacian"],
                        KRR_KERNEL_PRODUCTS=[[0, 1]], KRR_NYSTROM_N_LANDMARKS=5,
                        KRR_RANDOM_SEARCH_STAGE1=1, KRR_RANDOM_SEARCH_STAGE2=1,
                        KRR_BAYESIAN_SEARCH_TRIALS=0, KRR_RANDOM_SEARCH_N_JOBS=1,
                        KRR_DISTANCE_CACHE_N_JOBS=1)
                    config = work / "run.json"
                    config.write_text(json.dumps(values))
                    completed = subprocess.run([sys.executable, str(ROOT / "krr_cli.py"), "run", str(config)],
                        capture_output=True, text=True,
                        env={**os.environ, "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "1"})
                    self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                    self.assertEqual(np.load(work / backend / "kernel_weights.npy").shape, (3,))
                    self.assertEqual(np.load(work / backend / "gammas.npy").shape, (2,))
                    saved = json.loads((work / backend / "resolved_config.json").read_text())
                    self.assertEqual(saved["kernel_products"], [["a", "b"]])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional")
    def test_packed_device_cache_preserves_bandwidths_and_scores(self):
        from unittest.mock import patch

        import torch

        from composite_krr.backends.packed_distances import (
            PackedDistances,
            pack_distances,
        )
        from composite_krr.backends.torch_cache import distance_cache_to_pytorch
        from composite_krr.backends.torch_scoring import (
            score_candidates_from_cache_pytorch,
        )
        from composite_krr.kernels.bandwidth import _gamma_centers_from_distance_cache

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            asymmetric = torch.eye(7, device=device)
            asymmetric[0, 6] = 1.
            self.assertIs(pack_distances(asymmetric, panel_size=3), asymmetric)
            kwargs = dict(names=list("abcd"), kernel_types=self.types, kernel_products=self.products,
                          normalizations=["standard"] * 4, distance_backend="pytorch", pytorch_device=device)
            reference = build_distance_cache(self.X, self.y, self.cv, **kwargs)
            with patch("composite_krr.backends.packed_distances.pack_distances",
                       side_effect=lambda matrix: pack_distances(matrix, panel_size=3)):
                packed = build_distance_cache(self.X, self.y, self.cv, storage="device_packed", **kwargs)
            self.assertLess(packed.nbytes, reference.nbytes)
            self.assertTrue(any(isinstance(d, PackedDistances) for d in packed.folds[0].train_distances))
            scores = []
            centers = []
            for raw in (reference, packed):
                cache = distance_cache_to_pytorch(raw, device=device)
                centers.append(_gamma_centers_from_distance_cache(raw, [(1e-9, 100.)] * 4))
                scores.append(score_candidates_from_cache_pytorch(
                    alphas=[0.1, 0.25], gammas=[self.gammas] * 2, weights=[self.weights] * 2,
                    cache=cache, scoring="neg_mean_absolute_error", candidate_batch_size=2))
            np.testing.assert_array_equal(centers[0], centers[1])
            np.testing.assert_array_equal(scores[0], scores[1])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional")
    def test_additive_packed_kernel_expands_only_the_sum(self):
        from unittest.mock import patch

        import torch

        from composite_krr.backends.packed_distances import (
            PackedDistances,
            pack_distances,
        )
        from composite_krr.backends.torch_prediction import (
            composite_kernel_from_distances_pytorch as assemble,
        )

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in [torch.float32, torch.float64]:
                x = torch.arange(11, device=device, dtype=dtype)
                d = (x[:, None] - x[None, :]).abs()
                d[0, 1] += 0.25  # Diagonal panels retain both triangles.
                dense = [d, d.square(), d * 0.5]
                blocks = [pack_distances(block, panel_size=4) for block in dense]
                gammas = [[0.2, 0.1, 0.4], [0.1, 0.3, 0.2]]
                weights = [[0.3, 0.0, 0.7], [0.2, 0.5, 0.3]]
                with torch.no_grad():
                    for gs, ws in [(gammas[0], weights[0]), (gammas, weights)]:
                        args = dict(gammas=gs, weights=ws, kernel_types=["laplacian", "rbf", "laplacian"])
                        expected = assemble(dense, **args)
                        with patch.object(PackedDistances, "dense", side_effect=AssertionError("expanded a descriptor")):
                            result = assemble(blocks, **args)
                        torch.testing.assert_close(result, expected)
                        self.assertTrue(result.is_contiguous())
                        for alternate in [dense[-1], pack_distances(dense[-1], panel_size=3)]:
                            torch.testing.assert_close(assemble([*blocks[:2], alternate], **args), expected)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional")
    def test_cuda_laplacian_slab_tail_matches_dense(self):
        import torch

        from composite_krr.backends.torch_distances import (
            pairwise_self_lp_distance_pytorch,
        )

        if not torch.cuda.is_available():
            self.skipTest("CUDA required for tiled self distances")
        generator = torch.Generator().manual_seed(12)
        x = torch.randn(515, 14, dtype=torch.float64, generator=generator).cuda()[:, ::2]
        x[1] = x[0]
        dense = torch.cdist(x, x, p=1)
        tiled = pairwise_self_lp_distance_pytorch(x, p=1, device=x.device, dtype=x.dtype)
        torch.testing.assert_close(tiled, dense, rtol=0, atol=0)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional")
    def test_zero_additive_weight_still_contributes_to_products(self):
        from unittest.mock import patch

        import torch

        from composite_krr.backends import torch_solver as exact
        from composite_krr.backends.numpy_solver import KernelComponent
        blocks = [torch.as_tensor(b) for b in self.blocks[:2]]
        cs = [KernelComponent('a', .1, 0., 'rbf'), KernelComponent('b', .2, 1., 'laplacian')]
        with patch.object(exact, '_kernel_component_torch', wraps=exact._kernel_component_torch) as base:
            total = exact._composite_kernel_torch(blocks, blocks, cs, torch=torch)
            self.assertEqual(base.call_count, 1)
            product = exact._composite_kernel_torch(blocks, blocks, cs, torch=torch,
                                                     kernel_products=[(0, 1)], product_weights=[.5])
            self.assertEqual(base.call_count, 3)
            empty = exact._composite_kernel_torch(blocks[:1], blocks[:1], cs[:1], torch=torch)
            self.assertEqual(base.call_count, 3)
        torch.testing.assert_close(empty, torch.zeros_like(total))
        torch.testing.assert_close(product, total*(1+.5*torch.exp(-.1*torch.cdist(blocks[0], blocks[0])**2)))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional")
    def test_torch_training_gram_matches_dense_products(self):
        import torch

        from composite_krr.backends.numpy_solver import KernelComponent
        from composite_krr.backends.torch_solver import _training_kernel_torch

        rng = np.random.default_rng(12)
        blocks = [rng.normal(size=(515, width)) for width in (7, 2, 4, 5)]
        for block in blocks:
            block[513] = block[0]
        components = [KernelComponent(name, gamma, weight, kind) for name, gamma, weight, kind
                      in zip("abcd", self.gammas, self.weights[:4], self.types)]
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype, tol in [(torch.float64, 2e-12), (torch.float32, 5e-6)]:
                tensors = [torch.as_tensor(block, dtype=dtype, device=device) for block in blocks]
                for products in [[], self.products]:
                    weights = self.weights[:len(components) + len(products)]
                    expected = explicit_kernel(blocks, blocks, self.types, self.gammas, weights, products)
                    gram = _training_kernel_torch(tensors, components, torch=torch, kernel_products=products,
                                                  product_weights=weights[len(components):])
                    assert_allclose(gram.cpu().numpy(), expected, atol=tol, rtol=tol)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional and is not installed")
    def test_host_distance_blocks_keep_batched_product_scores(self):
        import torch

        from composite_krr.backends.torch_cache import distance_cache_to_pytorch
        from composite_krr.backends.torch_scoring import (
            score_candidates_from_cache_pytorch,
        )

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            scores = []
            for storage in ("device", "host"):
                raw = build_distance_cache(
                    self.X, self.y, self.cv, names=["a", "b", "c", "d"], kernel_types=self.types,
                    kernel_products=self.products, normalizations=["standard"] * 4,
                    distance_backend="pytorch", pytorch_device=device, storage=storage,
                )
                cache = distance_cache_to_pytorch(raw, device=device)
                for fold in cache.folds:
                    self.assertEqual(fold.y_train_transformed.device.type, device)
                    for block in fold.train_distances + fold.validation_train_distances:
                        self.assertEqual(block.device.type, "cpu" if storage == "host" else device)
                scores.append(score_candidates_from_cache_pytorch(
                    alphas=[0.1, 0.25], gammas=[self.gammas] * 2, weights=[self.weights] * 2,
                    cache=cache, scoring="neg_mean_absolute_error", candidate_batch_size=2,
                ))
            assert_allclose(scores[0], scores[1], atol=1e-12, rtol=1e-12)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional and is not installed")
    def test_torch_predictions_and_candidate_batches_match_numpy(self):
        import torch

        from composite_krr.backends.torch_prediction import (
            composite_kernel_from_distances_pytorch,
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for kind in ("exact", "nystrom"):
                with self.subTest(device=device, kind=kind):
                    expected = self.estimator(kind).fit(self.X[:12], self.y[:12]).predict(self.X[12:])
                    actual = self.estimator(kind, backend="pytorch", pytorch_device=device).fit(
                        self.X[:12], self.y[:12]).predict(self.X[12:])
                    assert_allclose(actual, expected, atol=1e-10)
                    cache = self.cache(kind, normalized=True)
                    estimator = TransformedTargetRegressor(regressor=self.estimator(kind, normalizations="standard"),
                                                           transformer=StandardScaler())
                    a, g, w = resolve_candidate_hyperparameter_arrays(estimator, [{}, {
                        "regressor__alpha": 0.4, "regressor__gammas": [0.3] * 4,
                        "regressor__kernel_weights": list(reversed(self.weights)),
                    }], cache)
                    expected_scores = score_candidates_from_cache(alphas=a, gammas=g, weights=w, cache=cache,
                                                                 scoring="neg_mean_absolute_error")
                    actual_scores = score_candidates_from_cache(alphas=a, gammas=g, weights=w, cache=cache,
                            scoring="neg_mean_absolute_error", backend="pytorch", pytorch_device=device,
                            pytorch_candidate_batch_size=2)
                    assert_allclose(actual_scores, expected_scores, atol=1e-10)
            distances = [cdist(b[:5], b[5:], metric="sqeuclidean" if k == "rbf" else "cityblock")
                         for b, k in zip(self.blocks, self.types)]
            tensors = [torch.as_tensor(d, device=device) for d in distances]
            expected = composite_kernel_from_distances(distances, gammas=self.gammas, weights=self.weights,
                        kernel_types=self.types, kernel_products=self.products)
            actual = composite_kernel_from_distances_pytorch(tensors, gammas=[self.gammas] * 2,
                    weights=[self.weights] * 2, kernel_types=self.types, kernel_products=self.products)
            assert_allclose(actual.cpu().numpy(), np.stack([expected, expected]), atol=1e-12)
            for tensor, distance in zip(tensors, distances):
                assert_array_equal(tensor.cpu().numpy(), distance)


if __name__ == "__main__":
    unittest.main()
