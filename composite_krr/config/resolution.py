"""Load, validate, resolve, and execute independent JSON/TOML run configurations."""
from __future__ import annotations

import hashlib
import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from composite_krr.config.legacy import (
    ALLOWED_FIELDS,
    PREDEFINED_FIELDS,
    from_flat,
    to_flat,
)
from composite_krr.config.schema import RunConfig
from composite_krr.execution import RunExecution, write_immutable as write_immutable


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def parse_json(text):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_invalid_constant)


def parse_assignment(value: str) -> tuple[str, Any]:
    key, separator, raw = value.partition("=")
    if not separator or not all(part.isidentifier() for part in key.split(".")):
        raise ValueError(f"Expected field.path=JSON, got {value!r}")
    return key, parse_json(raw)


@dataclass(frozen=True)
class KRRConfig:
    spec: RunConfig
    source_path: Path | None = None

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], *, source_path=None):
        if not isinstance(values, Mapping):
            raise ValueError("KRR configuration must be an object.")
        document = dict(values)
        if set(document) == {"krr"}:
            if not isinstance(document["krr"], dict):
                raise ValueError("krr must contain a configuration object.")
            document = document["krr"]
        if any(key in ALLOWED_FIELDS for key in document):
            document = from_flat(document)
        return cls(RunConfig.model_validate(document), Path(source_path).resolve() if source_path else None)

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        if path.suffix.lower() == ".json":
            values = parse_json(path.read_text())
        elif path.suffix.lower() == ".toml":
            values = tomllib.loads(path.read_text())
        else:
            raise ValueError("Configuration must be JSON or TOML; Python files are not executed.")
        return cls.from_mapping(values, source_path=path)

    @property
    def values(self):
        """Legacy flat view for callers migrating to .spec; never shared mutable state."""
        return to_flat(self.spec)

    def with_overrides(self, overrides: Mapping[str, Any]):
        if not overrides:
            return self
        if any(key in ALLOWED_FIELDS for key in overrides):
            if any(key not in ALLOWED_FIELDS for key in overrides):
                raise ValueError("Do not mix legacy uppercase and structured overrides.")
            values = self.values
            if self.spec.split.mode == "random" and self.spec.split.train_fraction is not None:
                values.pop("N_TRAIN", None)
            if "N_TRAIN" in overrides and "TRAIN_VAL_SPLIT" not in overrides:
                values.pop("TRAIN_VAL_SPLIT", None)
            if "TRAIN_VAL_SPLIT" in overrides and "N_TRAIN" not in overrides:
                values.pop("N_TRAIN", None)
            values.update(overrides)
            document = from_flat(values)
            document["template_preset"] = self.spec.template_preset
            return self.from_mapping(document, source_path=self.source_path)
        document = self.spec.model_dump(mode="json")
        if "split.n_train" in overrides and "split.train_fraction" not in overrides:
            document["split"].pop("train_fraction", None)
        if "split.train_fraction" in overrides and "split.n_train" not in overrides:
            document["split"].pop("n_train", None)
        for path, value in overrides.items():
            target = document
            keys = path.split(".")
            for key in keys[:-1]:
                if key not in target or not isinstance(target[key], dict):
                    raise ValueError(f"Unknown configuration path: {path}")
                target = target[key]
            target[keys[-1]] = value
        return self.from_mapping(document, source_path=self.source_path)

    def resolved(self, *, workspace=None):
        base = self.source_path.parent if self.source_path else Path.cwd()
        workspace = workspace or os.environ.get("KRR_WORKSPACE_ROOT")
        workspace = Path(workspace).resolve() if workspace else Path(__file__).resolve().parents[3]
        engine = workspace / "Composite-KRR"
        if not engine.exists() and (workspace / "KITE").is_dir():
            engine = workspace / "KITE"
        roots = {"@workspace/Composite-KRR": engine, "@workspace": workspace, "@krr": engine,
                 "@experiments": workspace / "experiments", "@reports": workspace / "reports"}
        # Historical configurations and existing clusters use the shorter name.
        bank = workspace / "local_descriptors"
        if not bank.is_dir() and (workspace / "desc").is_dir():
            bank = workspace / "desc"

        def resolve(value):
            for token, root in roots.items():
                if value == token or value.startswith(token + "/"):
                    path = root / value[len(token):].lstrip("/")
                    break
            else:
                if value.startswith("@"):
                    raise ValueError(f"Unknown workspace path token: {value}")
                path = base / Path(value).expanduser()
            path = path.resolve()
            for name in ("local_descriptors", "desc"):
                if path.is_relative_to(workspace / name):
                    return str((bank / path.relative_to(workspace / name)).resolve())
            return str(path)
        document = self.spec.model_dump(mode="json")
        for descriptor in document["descriptors"]:
            descriptor["path"] = resolve(descriptor["path"])
        document["target"]["path"] = resolve(document["target"]["path"])
        document["output"]["directory"] = resolve(document["output"]["directory"])
        if self.spec.split.mode == "predefined":
            for field in PREDEFINED_FIELDS.values():
                document["split"][field] = resolve(document["split"][field])
        return self.from_mapping(document, source_path=self.source_path)

    def portable(self, workspace):
        """Resolve relative paths, retaining workspace-relative tokens for cluster transfer."""
        root = Path(workspace).resolve()
        document = self.resolved(workspace=root).spec.model_dump(mode="json")
        def convert(value, original):
            try:
                relative = Path(value).relative_to(root)
            except ValueError:
                return value
            # The repository name is a stable key in study bundles and input manifests.
            if relative.parts and relative.parts[0] == "KITE":
                relative = Path("Composite-KRR", *relative.parts[1:])
            # Retain the manifest key supplied by a portable study, regardless
            # of the physical bank name on the planning host.
            if relative.parts and relative.parts[0] in ("desc", "local_descriptors"):
                for name in ("desc", "local_descriptors"):
                    if original.startswith(f"@workspace/{name}/"):
                        relative = Path(name, *relative.parts[1:])
                        break
            return "@workspace/" + str(relative)
        for descriptor, original in zip(document["descriptors"], self.spec.descriptors, strict=True):
            descriptor["path"] = convert(descriptor["path"], original.path)
        document["target"]["path"] = convert(document["target"]["path"], self.spec.target.path)
        document["output"]["directory"] = convert(document["output"]["directory"], self.spec.output.directory)
        if self.spec.split.mode == "predefined":
            for field in PREDEFINED_FIELDS.values():
                document["split"][field] = convert(document["split"][field], getattr(self.spec.split, field))
        return self.from_mapping(document)

    def validate(self, *, check_paths=True):
        spec = self.resolved().spec
        if check_paths:
            paths = [(d.path, {".npy", ".json"}) for d in spec.descriptors]
            paths.append((spec.target.path, {".npy", ".npz"}))
            if spec.split.mode == "predefined":
                paths.extend([(spec.split.train_indices, {".npy"}),
                              (spec.split.validation_folds, {".npy", ".npz"}),
                              (spec.split.test_indices, {".npy"})])
            for value, extensions in paths:
                path = Path(value)
                if path.suffix.lower() not in extensions:
                    raise ValueError(f"Expected {sorted(extensions)} input: {path}")
                if not path.is_file():
                    raise FileNotFoundError(f"Input file does not exist: {path}")
            from composite_krr.data.storage import load_descriptor_array
            for descriptor in spec.descriptors:
                if Path(descriptor.path).suffix.lower() == ".json":
                    load_descriptor_array(descriptor.path, descriptor.archive_key)
                elif descriptor.archive_key is not None:
                    raise ValueError("descriptor.archive_key applies to JSON shard manifests only.")
        from sklearn.metrics import get_scorer
        get_scorer("neg_root_mean_squared_error" if spec.search.scoring == "rmse" else spec.search.scoring)

    def canonical_json(self):
        document = self.spec.model_dump(mode="json")
        # Preserve the digest of existing resolved, shared-kernel configurations.
        if self.spec.model.mtl_mode == "shared_kernel":
            document["model"].pop("mtl_mode")
            default_grid = type(self.spec.search).model_fields["task_couplings"].get_default(call_default_factory=True)
            if document["search"]["task_couplings"] == default_grid:
                document["search"].pop("task_couplings")
        return json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n"

    def sha256(self):
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()


def run(configuration: KRRConfig) -> RunExecution:
    """Execute with an explicit configuration; no generated Python or global config imports."""
    from composite_krr.runner import run as execute
    return execute(configuration)


def json_schema():
    return RunConfig.model_json_schema()


def template(*, legacy=False):
    config = KRRConfig.from_mapping({
        "schema_version": 1, "seed": 1, "run_name": "example",
        "descriptors": [{"id": "descriptor", "path": "descriptor.npy", "kernel": "rbf"}],
        "target": {"path": "target.npy", "name": "target"},
        "split": {"mode": "random", "n_samples": 100, "train_fraction": 0.8},
        "output": {"directory": "output/example"},
    })
    if legacy:
        values = config.values
        values.pop("N_TRAIN", None)
        values.update(KRR_KERNEL="rbf", X_PCA_COMPONENTS=None, X_PCA_WHITEN=False)
        return values
    return config.spec.model_dump(mode="json")
