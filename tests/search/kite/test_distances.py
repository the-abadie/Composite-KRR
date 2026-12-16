"""Screening reuse must preserve ordered fold distances and the entire CV replay."""
import importlib.util
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from composite_krr.config import KRRConfig, run
from composite_krr.config.schema import G4Budget
from composite_krr.search.kite.distances import ScreeningDistances


class ConfigurationTests(unittest.TestCase):
    def test_reuse_requires_explicit_integer_budget(self):
        self.assertNotIn("screening_cache_bytes", G4Budget().model_dump())
        for invalid in (-1, True, 1.25):
            with self.assertRaises(ValueError):
                G4Budget(screening_cache_bytes=invalid)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class DistanceTests(unittest.TestCase):
    @staticmethod
    def fixture(normalization="standard", dtype="float64"):
        import torch

        from composite_krr.backends.packed_distances import pack_distances
        from composite_krr.backends.torch_cache import TorchDistanceCache, TorchFoldDistanceCache

        dtype = getattr(torch, dtype)
        folds = []
        for j in (1, 2):
            train = torch.full((4, 4), j * (2 if normalization == "standard" else 1), dtype=dtype)
            train.fill_diagonal_(0.)
            valid = torch.full((2, 4), j + 10, dtype=dtype)
            folds.append(TorchFoldDistanceCache(j, [pack_distances(train, 2)], [valid],
                         train[:, 0], None, None, None, prior_medians=(j * 3.,)))
        base = TorchDistanceCache(folds, ["a", "b"], ["rbf"] * 2, [normalization] * 2,
                                  [None] * 2, [False] * 2, "cpu", dtype)

        def build(index, family, *, fold_index=None):
            if fold_index is None:
                return base
            return replace(base, folds=[replace(folds[fold_index], fold_id=0)])
        return base, Mock(side_effect=build)

    def test_admission_uses_staged_payloads_and_original_fold_metadata(self):
        base, build = self.fixture()
        # Two folds, each with 12 packed training and 8 validation doubles.
        staging = ScreeningDistances(build, 320)
        entry = staging.stage(0, "mahalanobis:power:2.0", 2)
        self.assertEqual(entry.medians, (3., 6.))
        admitted = staging.promote(base, 0, "mahalanobis:matern32")
        self.assertEqual(build.call_count, 2)
        for actual, expected in zip(admitted.folds, base.folds, strict=True):
            self.assertEqual(actual.fold_id, expected.fold_id)
            self.assertIs(actual.y_train_transformed, expected.y_train_transformed)
            self.assertTrue(actual.train_distances[0].dense().equal(expected.train_distances[0].dense()))
            self.assertTrue(actual.validation_train_distances[0].equal(expected.validation_train_distances[0]))
        # Other blocks and metrics cannot hit despite identical shapes.
        staging.promote(base, 1, "mahalanobis:matern32")
        staging.promote(base, 0, "laplacian")
        self.assertEqual(build.call_count, 4)
        stats = staging.finish_screen()
        self.assertEqual((stats["admission_hits"], stats["peak_bytes"], stats["retained_bytes"]), (1, 320, 0))
        self.assertEqual(stats["h2d_bytes"] + stats["d2h_bytes"], 0)
        self.assertFalse(staging.entries)

    def test_disabled_and_oversize_rebuild(self):
        for limit in (0, 319):
            base, build = self.fixture()
            staging = ScreeningDistances(build, limit)
            staging.stage(0, "laplacian", 2)
            staging.promote(base, 0, "laplacian")
            stats = staging.finish_screen()
            self.assertEqual((build.call_count, stats["fold_builds"], stats["rebuilds"]), (3, 4, 1))
            self.assertEqual(stats["oversized"], int(limit > 0))
            self.assertEqual(stats["peak_bytes"], 0)

    def test_search_replay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            for name, data in [("x", x), ("z", x**2), ("y", x[:, 0] + x[:, 2]**2/4)]:
                np.save(root / f"{name}.npy", data)
            reference = None
            for label, limit in [("off", 0), ("admit", 200000)]:
                out = root / label / "g4h20" / "seed_1"
                cfg = KRRConfig.from_mapping(dict(
                    descriptors=[dict(id=k, path=str(root/f"{k}.npy"), kernel=f)
                                 for k, f in [("x", "rbf"), ("z", "laplacian")]],
                    target=dict(path=str(root/"y.npy"), normalization="standard"),
                    split=dict(mode="random", n_train=36, n_folds=3),
                    search=dict(paired_optimizer="g4h20", g4_budget=dict(starts=2, initial_evaluations=10,
                        expansion_strategy="decoupled", screening_strategy="s2", screening_cache_bytes=limit,
                        cycles=3, cycle_evaluations=20, metric_strategy="m4a")),
                    execution=dict(backend="pytorch", n_jobs=1, torch=dict(device="cpu"),
                                   distance_cache=dict(n_jobs=1, storage="device_packed")),
                    reporting=dict(search_profile=True), output=dict(directory=str(out)), verbosity=0))
                run(cfg)
                events = list(map(json.loads, (out/"search_history.jsonl").read_text().splitlines()))
                screens = [r for r in events if r["event"] == "g3_screen"]
                trace = ([(r["params"], r["mean_score"]) for r in events if r["event"] == "trial"],
                         [(r["directions"], r["added"]) for r in screens],
                         [r["reason"] for r in events if r["event"] == "g4_end"],
                         np.load(out/"y_predictions.npy").tolist())
                if reference is None:
                    reference = trace
                self.assertEqual(trace, reference)
                self.assertGreater(len(screens), 1)
                stats = [r["distances"] for r in screens]
                self.assertTrue(all(s["peak_bytes"] <= limit for s in stats))
                self.assertEqual(any(s["admission_hits"] for s in stats), bool(limit))
