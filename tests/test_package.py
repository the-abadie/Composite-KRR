"""The engine can load without checkout scripts or a particular import order."""
import shutil
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tests import ROOT


class PackageTests(unittest.TestCase):
    def test_solvers_import_before_estimators(self):
        # Discovery usually loads the estimators first and can hide circular imports.
        for module in ("numpy_solver", "torch_solver"):
            with self.subTest(module=module):
                subprocess.run(
                    [sys.executable, "-c", f"import composite_krr.backends.{module}"],
                    cwd=ROOT,
                    check=True,
                )

    def test_package_imports_in_isolation(self):
        script = textwrap.dedent("""
            import importlib
            import pkgutil
            import sys

            sys.path.insert(0, sys.argv[1])
            import composite_krr
            for module in pkgutil.walk_packages(composite_krr.__path__, "composite_krr."):
                importlib.import_module(module.name)
        """)
        with TemporaryDirectory() as temp:
            shutil.copytree(ROOT / "composite_krr", Path(temp) / "composite_krr",
                            ignore=shutil.ignore_patterns("__pycache__"))
            subprocess.run([sys.executable, "-I", "-c", script, temp], cwd=temp, check=True)
