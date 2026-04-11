from __future__ import annotations

from pathlib import Path


def relative_posix_path(path: Path | str, base: Path | str | None = None) -> str:
    candidate = Path(path)
    root = Path.cwd() if base is None else Path(base)
    try:
        return candidate.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return candidate.as_posix()
