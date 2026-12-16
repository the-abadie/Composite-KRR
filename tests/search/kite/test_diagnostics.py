"""Screening instrumentation must follow the existing G4 search."""
import importlib.util
import json
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from composite_krr.config import KRRConfig, run
from composite_krr.search.kite.diagnostics import ScreenTrace, check_details, stopping_summary


class StoppingTests(unittest.TestCase):
    def test_endpoint_and_cv_winner_are_independent(self):
        search = SimpleNamespace(journal=SimpleNamespace(best_trial=4),
                                 last_slsqp=dict(success=True, success_high_residual=True))
        check = dict(trial=4, **check_details(.1, 0., [0., 0.]))
        self.assertEqual(stopping_summary(search, "low_gain", check)["stationarity"], "failed")
        search.journal.best_trial = 5
        for reason in ("low_gain", "cycle_limit"):
            summary = stopping_summary(search, reason, check)
            self.assertFalse(summary["checked"])
            self.assertEqual(summary["stationarity"], "unchecked")
            self.assertTrue(summary["last_slsqp"]["success_high_residual"])
        self.assertEqual(check_details(0., None, [])["stationarity"], "incomplete")
        self.assertEqual(check_details(0., -.01, [])["stationarity"], "failed")
        self.assertFalse(check_details(0., 0., [0.])["gains_ok"])

    def test_reused_screen_and_diagnostic_at_low_gain_or_budget(self):
        from composite_krr.search.kite import optimization as g4

        x = np.array([0., 0., 1.])
        cache = SimpleNamespace(n_components=1, folds=[], kernel_types=["rbf"])
        for low, diagnostic, gradient, expected in (
            (False, False, 0., "cycle_limit"), (True, False, 0., "low_gain"),
            (True, True, 0., "converged"), (False, True, 1., "cycle_limit"),
            (False, False, None, "invalid_screen"),
        ):
            reuse = gradient == 0.
            budget = SimpleNamespace(starts=2, initial_evaluations=2, cycles=4 if low else 2,
                                     cycle_evaluations=2, alternative_restart=reuse,
                                     final_diagnostic_screen=diagnostic, low_gain_stopping=low)
            clock = SimpleNamespace(arm="g4s", limits=budget, screening_diagnostics=True, sync=lambda: None)
            journal = SimpleNamespace(best_trial=1, settings={})

            def expand(*args, diagnostics, **kwargs):
                if gradient is None:
                    raise g4.InvalidCandidate(0, "Nonfinite screen")
                diagnostics.update(point=x, gradient=np.array([gradient, 0., 0.]), blocks=[0],
                                   min_slope=0., capacity=False, added=0)
                return cache, [0], x

            with (patch.object(g4, "Search") as factory, patch.object(g4, "Local"),
                  patch.object(g4, "expand", side_effect=expand) as screens,
                  patch.object(g4, "attach_random_search_history")):
                search = factory.return_value
                search.screens = search.gradients = 0
                search.rejected = 0
                search.journal, search.clock = journal, clock
                search.bounds.return_value = np.array([[-2., 2.]]*2)
                search.trial.return_value = (1., 1.)
                search.best.best_score_ = -1.
                g4.optimize(cache, [.1, 1.], [[.1, 1.]], None, 1, "", journal, clock)
            stop = journal.settings["stopping"]
            self.assertEqual(stop["reason"], expected)
            if expected == "invalid_screen":
                self.assertEqual((screens.call_count, search.rejected, search.screens), (1, 1, 0))
                self.assertIsNone(stop["last_check"])
                self.assertEqual(stop["stationarity"], "unchecked")
                events = [call.args[0] for call in search.event.call_args_list]
                self.assertIn("g4_rejected", events)
                self.assertNotIn("g4_screen_cost", events)
                continue
            self.assertEqual(screens.call_count, 1 if reuse else 3)
            self.assertTrue(stop["checked"])
            check = stop["last_check"]
            self.assertEqual(check["diagnostic"], diagnostic)
            self.assertEqual(check["converged"], expected == "converged")
            self.assertEqual(check["screen_evaluations"], int(not reuse))
            self.assertEqual(check["screen_seconds"] > 0., not reuse)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class ScreenTraceTests(unittest.TestCase):
    def test_known_staging_rebuild_and_reuse(self):
        import torch

        from composite_krr.backends.torch_cache import TorchDistanceCache, TorchFoldDistanceCache
        from composite_krr.search.kite.screening import expand

        @dataclass
        class Matrix:
            nbytes: int
            device: torch.device = torch.device("cuda:0")
            dtype = torch.float64

            def to(self, *, device, dtype):
                return Matrix(self.nbytes, torch.device(device))

            def cpu(self):
                return self.to(device="cpu", dtype=self.dtype)

        def cache(family, n):
            folds = [TorchFoldDistanceCache(i, [Matrix(32)], [Matrix(16)], None, None, None,
                                            None, prior_medians=(1.,)) for i in range(n)]
            return TorchDistanceCache(folds, ["x"], [family], [], [], [], "cuda:0", torch.float64)

        base, extras = cache("laplacian", 2), {}
        builds = []

        def build(i, family, *, fold_index=None):
            builds.append(fold_index)
            return cache(family, 1 if fold_index is not None else 2)

        def evaluate(mix, point, *, adjoints, **kwargs):
            adjoints.extend([(Matrix(0), None, None)]*2)
            return None, 1., np.ones_like(point)

        search = SimpleNamespace(build=build, clock=SimpleNamespace(sync=lambda: None))
        params = dict(alpha=1., kernel_blocks=[7], kernel_types=["laplacian"], gammas=[1.], kernel_weights=[1.])
        for cycle in (1, 2):
            trace = ScreenTrace([7])
            with (trace.measure(search, base, extras),
                  patch("composite_krr.search.kite.objective.evaluate", evaluate),
                  patch("composite_krr.search.kite.gradients._contract",
                        side_effect=lambda data, *args, **kw: torch.zeros(len(data)))):
                expand(base, extras, params, "", [[.01, 100.]], build, lambda: False, [], cycle, None,
                       centers=[1.], source_blocks=[7], trace=trace)
            cost = trace.cost
            self.assertIs(search.build, build)
            self.assertEqual(builds, [0, 1, None])
            self.assertEqual(cost["after"]["device_bytes"], 192)
            self.assertEqual(cost["after"]["host_bytes"], 0)
            if cycle == 1:
                self.assertEqual(cost["before"]["device_bytes"], 96)
                self.assertEqual(cost["fold_builds"], 4)
                self.assertEqual(cost["builds"], [
                    dict(block=7, metric="l2", purpose=p, folds=2) for p in ("stage", "admit")])
                self.assertEqual(cost["device_to_host_bytes"], 96)
                self.assertEqual(cost["host_to_device_bytes"], 96)
                params.update(kernel_types=["rbf"], kernel_weights=[1.])
            else:
                self.assertEqual(cost["fold_builds"], 0)
                self.assertEqual(cost["cache_hits"], {"base": 1, "extra": 1})
                self.assertEqual(cost["device_to_host_bytes"] + cost["host_to_device_bytes"], 0)

    def test_replay_preserves_trials_gradients_and_predictions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.random.default_rng(2).normal(size=(45, 3))
            for name, data in (("x", x), ("z", x**2), ("y", np.exp(x[:, 0]+x[:, 2]**2/4))):
                np.save(root / f"{name}.npy", data)
            cfg = KRRConfig.from_mapping(dict(
                seed=1, descriptors=[dict(id=k, path=str(root/f"{k}.npy"), kernel=f)
                                     for k, f in (("x", "rbf"), ("z", "laplacian"))],
                target=dict(path=str(root/"y.npy"), normalization="log_standard"),
                split=dict(mode="random", n_train=36, n_folds=3),
                search=dict(paired_optimizer="g4h20", g4_budget=dict(starts=2, initial_evaluations=12,
                    cycles=2, cycle_evaluations=16, metric_strategy="m4a", screening_strategy="s2",
                    expansion_strategy="decoupled")),
                execution=dict(backend="pytorch", n_jobs=1, torch=dict(device="cpu"),
                               distance_cache=dict(n_jobs=1, storage="device_packed")),
                reporting=dict(search_profile=True), output=dict(directory=str(root)), verbosity=0))
            self.assertNotIn("screening_diagnostics", cfg.spec.reporting.model_dump())
            for arm in ("off", "on", "final"):
                out = root/arm/"g4h20"/"seed_1"
                run(cfg.with_overrides({"reporting.screening_diagnostics": arm != "off",
                                        "search.g4_budget.final_diagnostic_screen": arm == "final",
                                        "output.directory": str(out)}))
                events = list(map(json.loads, (out/"search_history.jsonl").read_text().splitlines()))
                summary = json.loads((out/"search_summary.json").read_text())
                end = next(e for e in events if e["event"] == "g4_end")
                costs = [e for e in events if e["event"] == "g4_screen_cost"]
                trials = [(e["params"], e["split_scores"]) for e in events if e["event"] == "trial"]
                gradients = [(e["trial"], e["projected_inf"]) for e in events if e["event"] == "g4_gradient"]
                scores = (trials, gradients, summary["selected"])
                pred = np.load(out/"y_predictions.npy")
                if arm == "off":
                    self.assertFalse(costs)
                    self.assertNotIn("stopping", end)
                    reference, predictions, control = scores, pred, end
                    continue
                self.assertEqual(scores, reference)
                np.testing.assert_array_equal(pred, predictions)
                stop = end["stopping"]
                self.assertEqual(stop, summary["settings"]["stopping"])
                self.assertEqual(stop["trial"], summary["best_trial"])
                self.assertEqual(len(costs), end["screens"])
                self.assertTrue(all(c["host_to_device_bytes"] == c["device_to_host_bytes"] == 0 for c in costs))
                self.assertGreater(costs[0]["fold_builds"], 0)
                self.assertEqual(stop["last_slsqp"]["call"], summary["settings"]["slsqp"]["calls"])
                extra = sum(c["diagnostic"] for c in costs)
                for key in ("objective_evaluations", "gradient_evaluations", "screens"):
                    self.assertEqual(end[key], control[key]+extra)
                if arm == "on":
                    self.assertEqual(end["reason"], control["reason"])
                    self.assertFalse(stop["last_check"]["diagnostic"])
                elif control["reason"] == "duplicate_stall":
                    self.assertEqual(stop["reason"], "duplicate_stall")
                    self.assertFalse(stop["last_check"]["diagnostic"])
                    self.assertEqual(extra, 0)
                else:
                    self.assertTrue(stop["checked"])
                    self.assertTrue(stop["last_check"]["diagnostic"])
                    self.assertEqual(extra, 1)
