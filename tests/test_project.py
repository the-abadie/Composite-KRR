"""Guard the software, preset and source identities independently."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

import kite
import krr_cli
from composite_krr import __version__
from composite_krr.config import KRRConfig, template
from composite_krr.provenance import engine_identity
from tests import ROOT


def generate(cli, *args):
    stream = StringIO()
    with redirect_stdout(stream):
        cli.main(["template", *args])
    return json.loads(stream.getvalue())


class ProjectTests(unittest.TestCase):
    def test_version(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertEqual((project["name"], project["version"]), ("kite", __version__))
        stream = StringIO()
        with redirect_stdout(stream), self.assertRaises(SystemExit) as result:
            kite.main(["--version"])
        self.assertEqual(result.exception.code, 0)
        self.assertEqual(stream.getvalue().strip(), f"KITE {__version__}")

    def test_named_templates_keep_released_settings(self):
        for preset, digest in {
            "kite-1.0": "b9b5303e370d6c2900aa8b3f08d234e4c3628c338e931b0d0a0fd6a9f5ae6e7b",
            "kite-1.1": "c0ab235001e5b794ef043659423c160b09c21938fd19d679d51ae6acf4c4bf43",
            "kite-1.2": "c64298e2660c9ce7763d645f2d7fe833392dbadfc82196d6b7ea387bdb23f716",
        }.items():
            with self.subTest(preset=preset):
                data = (ROOT / f"presets/{preset}.json").read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
                declared = generate(kite, "--preset", preset)
                self.assertEqual(declared.pop("template_preset"), preset)
                self.assertEqual(declared, json.loads(data))
        self.assertEqual(generate(kite), generate(kite, "--preset", "kite-1.2"))

    def test_12_cache_is_the_only_recipe_change_and_zero_opts_out(self):
        previous = generate(kite, "--preset", "kite-1.1")
        current = generate(kite)
        cache = current["search"]["g4_budget"]
        self.assertEqual(cache["screening_cache_bytes"], 6 * 2**30)
        self.assertIs(cache["screening_cache_across_cycles"], True)
        self.assertEqual(cache["screening_cache_policy"], "fixed")
        config = KRRConfig.from_mapping(current)
        lru = config.with_overrides({"search.g4_budget.screening_cache_policy": "lru"})
        self.assertEqual(lru.spec.search.g4_budget.screening_cache_policy, "lru")
        self.assertNotIn("screening_cache_policy", lru.spec.search.g4_budget.model_dump())
        resized = config.with_overrides({"search.g4_budget.screening_cache_bytes": 12 * 2**30})
        self.assertEqual(resized.spec.search.g4_budget.screening_cache_bytes, 12 * 2**30)
        self.assertTrue(resized.spec.search.g4_budget.screening_cache_across_cycles)
        self.assertEqual(resized.spec.search.g4_budget.screening_cache_policy, "fixed")
        admission = config.with_overrides({"search.g4_budget.screening_cache_across_cycles": False})
        self.assertFalse(admission.spec.search.g4_budget.screening_cache_across_cycles)
        self.assertEqual(admission.spec.search.g4_budget.screening_cache_bytes, 6 * 2**30)

        disabled = config.with_overrides({"search.g4_budget.screening_cache_bytes": 0})
        self.assertFalse(disabled.spec.search.g4_budget.screening_cache_across_cycles)
        self.assertEqual(disabled.spec.search.g4_budget.screening_cache_bytes, 0)
        self.assertEqual(disabled.spec.template_preset, "kite-1.2")
        effective = disabled.spec.model_dump(mode="json")
        for name in ("run_name", "output", "template_preset"):
            self.assertNotEqual(effective.pop(name), previous.pop(name))
        self.assertEqual(effective, previous)
        self.assertEqual(generate(krr_cli, "--preset", "kite-1.2"), json.loads(
            (ROOT / "presets/kite-1.2.json").read_bytes()))

    def test_staged_bayes_and_unlabelled_configs(self):
        self.assertEqual(generate(krr_cli), template())
        staged = generate(kite, "--preset", "staged-bayes")
        self.assertEqual(staged, {**template(), "template_preset": "staged-bayes"})
        config = KRRConfig.from_mapping(staged)
        for overrides in ({"seed": 12}, {"SEED": 12}):
            updated = config.with_overrides(overrides)
            self.assertEqual(updated.spec.template_preset, "staged-bayes")
            self.assertEqual(updated.spec.seed, 12)
        unlabelled = KRRConfig.load(ROOT / "presets/kite-1.1.json")
        self.assertNotIn("template_preset", json.loads(unlabelled.canonical_json()))
        self.assertIsNone(unlabelled.spec.template_preset)

    def test_git_identity_uses_engine_root_and_detects_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

            git("init", "-q")
            git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                "commit", "--allow-empty", "-qm", "fixture")
            identity = engine_identity(None, root=root)
            self.assertEqual(identity["source"], "git")
            self.assertEqual(identity["commit"], git("rev-parse", "HEAD"))
            self.assertIs(identity["dirty"], False)
            (root / "experiment.py").touch()
            self.assertIs(engine_identity(None, root=root)["dirty"], True)

    def test_plan_revision_requires_matching_source_tree(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            env = {"KITE_FROZEN_ROOT": str(root), "KITE_FROZEN_COMMIT": "a" * 40}
            with patch.dict(os.environ, env):
                identity = engine_identity("kite-1.1", root=root)
                self.assertEqual(identity, dict(version=__version__, template_preset="kite-1.1",
                                                source="plan", commit="a" * 40, dirty=None))
                self.assertIsNone(engine_identity(None, root=root / "other")["commit"])
                os.environ["KITE_FROZEN_COMMIT"] = "invalid"
                self.assertEqual(engine_identity(None, root=root)["source"], "unknown")
