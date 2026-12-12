"""Shared execution result and immutable configuration writer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def write_immutable(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x") as handle:
            handle.write(text)
    except FileExistsError:
        if path.read_text() != text:
            raise FileExistsError(f"Refusing to replace different configuration: {path}") from None


@dataclass(frozen=True)
class RunExecution:
    returncode: int
    output_dir: Path
    config_sha256: str

    @property
    def output_directory(self):
        return self.output_dir
