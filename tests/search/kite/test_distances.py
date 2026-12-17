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
from tests import ROOT


class ConfigurationTests(unittest.TestCase):
    def test_configs_without_policy_preserve_lru(self):
        self.assertNotIn("screening_cache_policy", G4Budget().model_dump())
        with self.assertRaisesRegex(ValueError, "positive screening_cache_bytes"):
            G4Budget(screening_cache_policy="fixed")
        with self.assertRaises(ValueError):
            G4Budget(screening_cache_policy="random", screening_cache_bytes=320)
        with self.assertRaises(ValueError):
            G4Budget(screening_cache_policy="random", screening_cache_bytes=0, screening_cache_across_cycles=True)
        self.assertEqual(G4Budget(screening_cache_policy="fixed", screening_cache_bytes=0).model_dump(),
                         G4Budget().model_dump())
        self.assertEqual(G4Budget(screening_cache_policy="lru", screening_cache_bytes=320).model_dump(),
                         G4Budget(screening_cache_bytes=320).model_dump())

    def test_reuse_requires_explicit_integer_budget(self):
        self.assertNotIn("screening_cache_bytes", G4Budget().model_dump())
        for invalid in (-1, True, 1.25):
            with self.assertRaises(ValueError):
                G4Budget(screening_cache_bytes=invalid)
        with self.assertRaisesRegex(ValueError, "positive screening_cache_bytes"):
            G4Budget(screening_cache_by_fold=True)
        disabled = G4Budget(screening_cache_by_fold=True, screening_cache_across_cycles=True,
                            screening_cache_bytes=0)
        self.assertEqual(disabled.model_dump(), G4Budget().model_dump())
        self.assertNotIn("screening_cache_by_fold", disabled.model_dump())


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

    def test_cross_cycle_lru_and_search_isolation(self):
        for normalization, dtype, size in [("standard", "float64", 320), ("none", "float64", 320),
                                            ("standard", "float32", 160)]:
            base, build = self.fixture(normalization, dtype)
            staging = ScreeningDistances(build, 2 * size, across_cycles=True)
            first = staging.stage(0, "laplacian", 2)
            self.assertEqual(first.nbytes, size)
            self.assertEqual(first.matrices[0][0].dtype, base.dtype)
            self.assertEqual(first.matrices[0][0].dense()[0, 1], 2 if normalization == "standard" else 1)
            staging.stage(1, "laplacian", 2)
            self.assertEqual(staging.finish_screen()["retained_bytes"], 2 * size)
            staging.start_screen()
            self.assertIs(first, staging.stage(0, "l1:matern32", 2))
            staging.stage(0, "mahalanobis:power:2.0", 2)
            self.assertIn((0, "l1"), staging.entries)
            self.assertNotIn((1, "l1"), staging.entries)
            staging.stage(1, "laplacian", 2)
            stats = staging.finish_screen()
            self.assertEqual((stats["screen_hits"], stats["evictions"], stats["rebuilds"]), (1, 2, 1))
            self.assertEqual(build.call_count, 8)
            self.assertEqual(stats["peak_bytes"], 2 * size)

    def test_fixed_retention_streams_misses_without_replacing_the_first_entries(self):
        for by_fold in (False, True):
            base, build = self.fixture()
            staging = ScreeningDistances(build, 2 * 320, across_cycles=True, by_fold=by_fold,
                                         policy="fixed")
            for cycle in range(2):
                staging.start_screen()
                staging.stage(0, "laplacian", 2)
                staging.stage(1, "laplacian", 2)
                transient = staging.stage(0, "mahalanobis:power:2.0", 2)
                self.assertEqual(transient.medians, (3., 6.))
                staging.promote(base, 0, "l1:matern32")
                staging.promote(base, 0, "mahalanobis:matern32")
                stats = staging.finish_screen()
                self.assertEqual(stats["policy"], "fixed")
                self.assertEqual(stats["bypassed"], 2 if by_fold else 1)
                self.assertEqual((stats["retained_bytes"], stats["evictions"], stats["oversized"]), (640, 0, 0))
                self.assertEqual((stats["screen_hits"], stats["admission_hits"]), (2 * cycle, 1))
                self.assertEqual(stats["fold_builds"], 8 - 4 * cycle)
            staging.clear()
            self.assertEqual(staging.retained, 0)
            self.assertFalse(staging.entries)

    def test_partial_fold_reuse_for_screen_and_promotion(self):
        for normalization, dtype, size in [("standard", "float64", 160), ("none", "float64", 160),
                                            ("standard", "float32", 80)]:
            base, build = self.fixture(normalization, dtype)
            staging = ScreeningDistances(build, size, by_fold=True, across_cycles=True)
            first = staging.stage(0, "laplacian", 2)
            self.assertEqual(first.nbytes, 2 * size)
            self.assertEqual(staging.finish_screen()["retained_bytes"], size)
            staging.start_screen()
            # Fold 1 still hits even though building fold 0 evicts it.
            repeated = staging.stage(0, "l1:matern32", 2)
            self.assertIs(repeated.matrices[1], first.matrices[1])
            self.assertEqual(repeated.medians, (3., 6.))
            self.assertEqual(list(staging.entries), [(0, "l1", 0)])
            admitted = staging.promote(base, 0, "laplacian")
            self.assertEqual([c.kwargs["fold_index"] for c in build.call_args_list], [0, 1, 0, 1])
            for fold, expected in zip(admitted.folds, base.folds, strict=True):
                self.assertEqual(fold.fold_id, expected.fold_id)
                self.assertIs(fold.y_train_transformed, expected.y_train_transformed)
                self.assertEqual(fold.train_distances[0].dtype, base.dtype)
                self.assertTrue(fold.train_distances[0].dense().equal(expected.train_distances[0].dense()))
                self.assertTrue(fold.validation_train_distances[0].equal(expected.validation_train_distances[0]))
            stats = staging.finish_screen()
            self.assertEqual((stats["screen_fold_hits"], stats["admission_fold_hits"]), (1, 1))
            self.assertEqual((stats["screen_hits"], stats["admission_hits"]), (0, 0))
            self.assertEqual((stats["fold_builds"], stats["fold_rebuilds"], stats["evictions"]), (2, 2, 1))
            self.assertEqual((stats["peak_bytes"], stats["oversized"]), (size, 0))
            staging.start_screen()
            staging.promote(base, 1, "laplacian")
            staging.promote(base, 0, "mahalanobis:matern32")
            self.assertEqual(staging.finish_screen()["fold_builds"], 4)

    def test_fold_opt_out_and_oversize(self):
        for limit in (0, 159, 160):
            base, build = self.fixture()
            staging = ScreeningDistances(build, limit, by_fold=True)
            staging.stage(0, "laplacian", 2)
            staging.promote(base, 0, "laplacian")
            stats = staging.finish_screen()
            self.assertEqual(stats["oversized"], 2 if limit == 159 else 0)
            self.assertEqual(stats["evictions"], int(limit == 160))
            self.assertEqual(stats["fold_builds"], 3 if limit == 160 else 4)
            self.assertEqual(stats["retained_bytes"], 0)
            self.assertFalse(staging.entries)

    def test_search_replay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            # A nonlinear target exercises alternate metrics on the first screen.
            y = np.sin(2 * x[:, 0]) + np.cos(2 * x[:, 2])
            for name, data in [("x", x), ("z", x**2), ("y", y)]:
                np.save(root / f"{name}.npy", data)
            reference = None
            admissions = []
            preset = KRRConfig.load(ROOT / "presets/kite-1.2.json").with_overrides({
                "descriptors": [dict(id=k, path=str(root/f"{k}.npy"), kernel=f)
                                for k, f in [("x", "rbf"), ("z", "laplacian")]],
                "target.path": str(root/"y.npy"),
                "split": dict(mode="random", n_train=36, n_folds=3),
                "search.g4_budget.starts": 2,
                "search.g4_budget.initial_evaluations": 10,
                "search.g4_budget.cycles": 3,
                "search.g4_budget.cycle_evaluations": 20,
                "execution": dict(backend="pytorch", n_jobs=1, torch=dict(device="cpu"),
                                  distance_cache=dict(n_jobs=1, storage="device_packed")),
                "reporting.screening_diagnostics": True,
                "verbosity": 0,
            })
            cap = "search.g4_budget.screening_cache_bytes"
            across = "search.g4_budget.screening_cache_across_cycles"
            by_fold = "search.g4_budget.screening_cache_by_fold"
            policy = "search.g4_budget.screening_cache_policy"
            for label, options, limit, keep in [
                ("off", {cap: 0}, 0, False),
                ("admit", {across: False}, 6 * 2**30, False),
                ("across", {}, 6 * 2**30, True),
                ("stress", {cap: 21000, policy: "lru"}, 21000, True),
                # Three of four alternates fit. A retained winner can also be active next cycle.
                ("fixed", {cap: 62208}, 62208, True),
                ("folds", {by_fold: True}, 6 * 2**30, True),
                ("partial", {by_fold: True, cap: 7000, policy: "lru"}, 7000, True),
            ]:
                out = root / label / "g4h20" / "seed_1"
                cfg = preset.with_overrides({"output.directory": str(out), **options})
                if not limit:
                    with self.assertRaisesRegex(ValueError, "positive screening_cache_bytes"):
                        cfg.with_overrides({"search.g4_budget.screening_cache_across_cycles": True})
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
                expected_policy = options.get(policy, "fixed") if limit else "lru"
                self.assertTrue(all(s.get("policy", "lru") == expected_policy for s in stats))
                self.assertTrue(all(s["peak_bytes"] <= limit == s["limit_bytes"] for s in stats))
                self.assertTrue(all(s["by_fold"] == options.get(by_fold, False) for s in stats))
                costs = [r for r in events if r["event"] == "g4_screen_cost"]
                if label == "off":
                    admissions = [sum(b["purpose"] == "admit" for b in cost["builds"]) for cost in costs]
                    self.assertGreater(sum(admissions), 0)
                for snapshot, cost in zip(stats, costs, strict=True):
                    self.assertEqual(cost["fold_builds"], snapshot["fold_builds"])
                    self.assertEqual(cost["cache_hits"].get("staged", 0), snapshot["screen_hits"])
                    self.assertEqual(cost["cache_hits"].get("promotion", 0), snapshot["admission_hits"])
                    self.assertEqual(cost["cache_hits"].get("staged_folds", 0), snapshot["screen_fold_hits"])
                    self.assertEqual(cost["cache_hits"].get("promotion_folds", 0), snapshot["admission_fold_hits"])
                    self.assertEqual(cost["after"]["staged_host_bytes"], snapshot["retained_bytes"])
                    self.assertEqual(cost["host_to_device_bytes"] + cost["device_to_host_bytes"], 0)
                if label == "fixed":
                    self.assertTrue(all(s["policy"] == "fixed" and not s["evictions"] for s in stats))
                    self.assertGreater(sum(s["bypassed"] for s in stats), 0)
                    self.assertGreater(sum(s["screen_hits"] for s in stats), 0)
                elif label in ("stress", "partial"):
                    self.assertTrue(any(s["evictions"] and s["rebuilds"] for s in stats))
                    if label == "partial":
                        self.assertTrue(any(s["admission_fold_hits"] or s["screen_fold_hits"] for s in stats))
                else:
                    self.assertEqual([s["admission_hits"] for s in stats],
                                     admissions if limit else [0] * len(stats))
                    self.assertEqual(any(s["screen_hits"] for s in stats), keep)
                    if keep:
                        self.assertFalse(any(s["rebuilds"] for s in stats))
