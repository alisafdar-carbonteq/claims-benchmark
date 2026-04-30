from __future__ import annotations

from pathlib import Path


COMPARISON_PLOTS_DIR_NAME = "comparison_plots"


def runs_root(data_root: str | Path) -> Path:
    return Path(data_root) / "runs"


def resolve_runs_suite_dir(
    data_root: str | Path,
    runs_suite: str | Path | None,
    *,
    default_suite: str,
) -> Path:
    suite_value = str(runs_suite or "").strip() or default_suite
    if not suite_value.strip():
        raise ValueError("Run suite cannot be empty.")

    root = runs_root(data_root).resolve(strict=False)
    candidate = Path(suite_value).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve(strict=False)
    else:
        as_given = candidate.resolve(strict=False)
        resolved = as_given if _is_relative_to(as_given, root) else (root / candidate).resolve(strict=False)

    if not _is_relative_to(resolved, root):
        raise ValueError(f"Run suite must resolve under {root}: {resolved}")
    return resolved


def comparison_plots_dir_for_suite(suite_dir: str | Path) -> Path:
    return Path(suite_dir) / COMPARISON_PLOTS_DIR_NAME


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
