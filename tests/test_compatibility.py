"""Regression checks for serialized objects and imports used outside this checkout."""
import ast
import pickle
import subprocess
import sys
import unittest

from run_config import KRRConfig
from tests import ROOT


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
                    cwd=ROOT,
                    check=True,
                )

    def test_package_does_not_import_checkout_entry_points(self):
        # The independently hashed descriptor reader has one adapter in data/.
        package = ROOT / "composite_krr"
        checkout = {path.stem for path in ROOT.glob("*.py")}
        for path in package.rglob("*.py"):
            imports = set()
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    imports.update(name.name.split(".")[0] for name in node.names)
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    imports.add(node.module.split(".")[0])
            if path == package / "data" / "storage.py":
                imports.discard("descriptor_storage")
            self.assertFalse(checkout & imports, (path, checkout & imports))
