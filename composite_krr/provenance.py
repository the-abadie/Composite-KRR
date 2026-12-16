"""Capture the engine identity once, before a fit creates any files."""

import os
from pathlib import Path
import re
import subprocess

from composite_krr import __version__


def engine_identity(template_preset, *, root=Path(__file__).resolve().parents[1]):
    identity = {
        "version": __version__,
        "template_preset": template_preset,
        "source": "unknown",
        "commit": None,
        "dirty": None,
    }
    if not (root / ".git").exists():
        # A plan unpacks tracked files into a temporary tree without Git metadata.
        frozen = os.environ.get("KITE_FROZEN_ROOT")
        commit = os.environ.get("KITE_FROZEN_COMMIT", "")
        if frozen and Path(frozen).resolve() == root and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", commit):
            identity.update(source="plan", commit=commit)
        return identity

    try:
        status = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain=v2", "--branch", "--untracked-files=normal"],
            cwd=root, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            capture_output=True, check=True, timeout=5,
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return identity
    for line in status:
        if line.startswith(b"# branch.oid ") and not line.endswith(b"(initial)"):
            identity.update(source="git", commit=line.split()[-1].decode("ascii"),
                            dirty=any(not entry.startswith(b"# ") for entry in status))
            break
    return identity
