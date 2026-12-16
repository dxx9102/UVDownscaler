"""Helpers for writing relocatable path metadata in JSON artifacts."""

from __future__ import annotations

import os
from pathlib import Path

PORTABLE_DATA_ROOT = Path("data/uv10")


def artifact_path(path: str | Path, *, base: str | Path | None = None) -> str:
    """Render a local artifact path relative to the invocation directory."""

    resolved = os.path.abspath(Path(path).expanduser())
    origin = os.path.abspath(Path.cwd() if base is None else Path(base).expanduser())
    return Path(os.path.relpath(resolved, origin)).as_posix()


def data_path(path: str | Path, data_root: str | Path) -> str:
    """Render a dataset path under the documented logical data mount."""

    resolved = Path(os.path.abspath(Path(path).expanduser()))
    root = Path(data_root).expanduser().resolve()
    try:
        return (PORTABLE_DATA_ROOT / resolved.relative_to(root)).as_posix()
    except ValueError:
        return artifact_path(resolved)
