"""Regression checks for serialized objects and imports used outside this checkout."""
import pickle
import subprocess
import sys
import unittest
from pathlib import Path

from run_config import KRRConfig


class CompatibilityTests(unittest.TestCase):
    def test_historical_pickle_globals(self):
        # Protocol 0 GLOBAL references resolve names without loading external files.
        for module, name in [
            ("class_CompositeDescriptor", "CompositeDescriptor"),
            ("class_CompositeKRR", "KernelComponent"),
            ("class_Target", "Target"),
            ("config_schema", "RunConfig"),
            ("run_config", "KRRConfig"),
            ("preprocess", "BoundedYeoJohnsonTransformer"),
            ("target_readout", "ExtensiveTargetRegressor"),
            ("kernel_cache", "DistanceCache"),
            ("nystrom_cache", "NystromDistanceCache"),
            ("search_random", "StagedRandomSearchResult"),
            ("search_bayes", "BayesianSearchResult"),
            ("saved_model", "SavedExactModel"),
        ]:
            with self.subTest(module=module, name=name):
                cls = pickle.loads(f"c{module}\n{name}\n.".encode("ascii"))
                self.assertEqual(cls.__name__, name)

    def test_experiment_imports(self):
        from estimator_factory import make_composite_krr_regressor
        from g1 import SearchClock
        from g3 import _groups
        from metric_search import decode
        from run_config import run, write_immutable
        from search_random import _gamma_centers_from_distance_cache

        for helper in (make_composite_krr_regressor, SearchClock, _groups, decode,
                       run, write_immutable, KRRConfig.load, _gamma_centers_from_distance_cache):
            self.assertTrue(callable(helper))

    def test_solvers_import_before_estimators(self):
        # The full suite normally imports estimators before these legacy entry points.
        for module in ("class_CompositeKRR", "torch_exact_krr"):
            with self.subTest(module=module):
                subprocess.run(
                    [sys.executable, "-c", f"import {module}"],
                    cwd=Path(__file__).resolve().parents[1],
                    check=True,
                )
