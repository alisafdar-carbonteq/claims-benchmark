from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Any, Iterable

import orjson
import pandas as pd

from claimbench.utils.jsonl import read_jsonl


RUN_ARTIFACT_FILES = frozenset(
    {
        "run_config.json",
        "global_metrics.json",
        "latency_metrics.json",
        "cost_metrics.json",
        "category_metrics.csv",
        "null_field_metrics.csv",
        "sample_metrics.jsonl",
        "predictions.jsonl",
        "parsed_predictions.json",
    }
)
COMPARISON_ARTIFACT_FILES = frozenset(
    {
        "comparison_summary.csv",
        "category_comparison_summary.csv",
    }
)
BINARY_SUFFIXES = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"})
RAW_SUFFIXES = frozenset({".pdf", ".csv"})
SKIPPED_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "build",
        "dist",
        "wheels",
    }
)


@dataclass(frozen=True)
class DataExplorerBundle:
    root_dir: Path
    selected_dirs: list[Path]
    files_df: pd.DataFrame
    runs_df: pd.DataFrame
    global_df: pd.DataFrame
    category_df: pd.DataFrame
    sample_df: pd.DataFrame
    predictions_df: pd.DataFrame
    datasets_df: pd.DataFrame
    raw_files_df: pd.DataFrame
    joined_df: pd.DataFrame


@dataclass(frozen=True)
class ComparisonExplorerBundle:
    """DataFrames aligned with ``generate_comparison_plots`` (latest run per variant)."""

    root_dir: Path
    runs_dir: Path
    comparison_runs_df: pd.DataFrame
    comparison_category_df: pd.DataFrame
    comparison_latency_category_df: pd.DataFrame
    comparison_latency_detail_df: pd.DataFrame
    comparison_category_e2e_quantiles_df: pd.DataFrame


def resolve_data_root(
    root_dir: Path | str = "data",
    *,
    repo_root: Path | str | None = None,
    allow_outside_data: bool = False,
) -> Path:
    root = Path(root_dir)
    base = Path(repo_root) if repo_root is not None else Path.cwd()
    if not root.is_absolute():
        root = base / root
    resolved = root.resolve(strict=False)
    if allow_outside_data:
        return resolved

    allowed = (base / "data").resolve(strict=False)
    if not _is_relative_to(resolved, allowed):
        raise ValueError(f"Data explorer root must stay under {allowed}: {resolved}")
    return resolved


def resolve_selected_dirs(root_dir: Path | str, selected_dirs: Iterable[Path | str]) -> list[Path]:
    root = Path(root_dir).resolve(strict=False)
    resolved: list[Path] = []
    for raw_value in selected_dirs:
        value = str(raw_value).strip()
        if not value:
            continue
        candidate = _resolve_selected_path(root, value)
        if not _is_relative_to(candidate, root):
            raise ValueError(f"Selected directory must stay under {root}: {candidate}")
        if candidate.is_dir() and candidate not in resolved:
            resolved.append(candidate)
    return resolved or [root]


def discover_selectable_directories(
    root_dir: Path | str = "data",
    *,
    include_runs: bool = True,
    include_processed: bool = True,
    include_raw: bool = True,
    repo_root: Path | str | None = None,
    allow_outside_data: bool = False,
) -> pd.DataFrame:
    root = resolve_data_root(
        root_dir,
        repo_root=repo_root,
        allow_outside_data=allow_outside_data,
    )
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return _dataframe(rows)

    for directory in _walk_dirs(root):
        relative = _relative_posix(directory, root)
        if not _include_directory(relative, include_runs, include_processed, include_raw):
            continue
        direct_files = [path for path in directory.iterdir() if path.is_file()]
        rows.append(
            {
                "path": str(directory),
                "relative_path": relative,
                "depth": 0 if relative == "." else len(Path(relative).parts),
                "artifact_types": ", ".join(_artifact_types(directory, direct_files)),
                "direct_file_count": len(direct_files),
                "recursive_file_count": _recursive_file_count(directory),
                "size_bytes": sum(path.stat().st_size for path in direct_files),
            }
        )
    return _dataframe(rows).sort_values(["depth", "relative_path"], ignore_index=True)


def load_data_explorer_bundle(
    root_dir: Path | str = "data",
    *,
    selected_dirs: Iterable[Path | str] | None = None,
    include_runs: bool = True,
    include_processed: bool = True,
    include_raw: bool = True,
    repo_root: Path | str | None = None,
    allow_outside_data: bool = False,
) -> DataExplorerBundle:
    root = resolve_data_root(
        root_dir,
        repo_root=repo_root,
        allow_outside_data=allow_outside_data,
    )
    selections = resolve_selected_dirs(root, selected_dirs or [root])
    files_df = build_files_frame(root, selections)
    run_dirs = _filter_dirs(_discover_run_dirs(selections), root, include_runs, "runs")
    dataset_paths = _filter_files(_discover_dataset_files(selections), root, include_processed, "processed")
    raw_files = _filter_files(_discover_raw_files(selections), root, include_raw, "raw")

    runs_df = _runs_frame(root, run_dirs)
    global_df = _global_metrics_frame(run_dirs)
    category_df = _category_metrics_frame(run_dirs)
    sample_df = _sample_metrics_frame(run_dirs)
    predictions_df = _predictions_frame(run_dirs)
    datasets_df = _datasets_frame(root, dataset_paths)
    raw_files_df = _raw_files_frame(root, raw_files)
    joined_df = _joined_frame(sample_df, predictions_df)

    return DataExplorerBundle(
        root_dir=root,
        selected_dirs=selections,
        files_df=files_df,
        runs_df=runs_df,
        global_df=global_df,
        category_df=category_df,
        sample_df=sample_df,
        predictions_df=predictions_df,
        datasets_df=datasets_df,
        raw_files_df=raw_files_df,
        joined_df=joined_df,
    )


def load_comparison_analysis_bundle(
    root_dir: Path | str = "data",
    *,
    runs_subdir: str = "runs",
    repo_root: Path | str | None = None,
    allow_outside_data: bool = False,
) -> ComparisonExplorerBundle:
    """Load the same tabular inputs used by ``generate_comparison_plots``.

    Scans ``<root>/<runs_subdir>/*/`` for complete benchmark runs (``run_config.json``,
    ``global_metrics.json``, ``latency_metrics.json``, ``cost_metrics.json``), keeps the
    newest run per configuration variant (see ``select_latest_runs_by_variant``), and
    returns three DataFrames:

    - ``comparison_runs_df``: global macro quality, latency quantiles, cost (one row per variant).
    - ``comparison_category_df``: per-category quality from ``category_metrics.csv`` when present.
    - ``comparison_latency_category_df``: mean latency per category from ``sample_metrics.jsonl``
      (server E2E for vLLM, client E2E for Gemini), matching the comparison script.
    - ``comparison_latency_detail_df``: per-variant p50/p90/p95 from ``latency_metrics.json``
      (``server_e2e_*``, ``server_ttft_*``, ``server_queue_*``, ``client_e2e_*``).
    - ``comparison_category_e2e_quantiles_df``: per (variant, category) p50/p90/p95 of the
      benchmark E2E column (server for vLLM, client for Gemini).
    """
    root = resolve_data_root(
        root_dir,
        repo_root=repo_root,
        allow_outside_data=allow_outside_data,
    )
    runs_path = (root / runs_subdir).resolve(strict=False)
    if not runs_path.is_dir():
        empty = _dataframe([])
        return ComparisonExplorerBundle(root, runs_path, empty, empty, empty, empty, empty)

    from claimbench.use_cases.generate_comparison_plots import (
        comparison_category_e2e_quantiles_frame,
        comparison_category_frame,
        comparison_category_latency_frame,
        comparison_frame,
        comparison_latency_metrics_detail_frame,
        discover_complete_runs,
        select_latest_runs_by_variant,
    )

    completed = discover_complete_runs(runs_path)
    selected = select_latest_runs_by_variant(completed)
    return ComparisonExplorerBundle(
        root_dir=root,
        runs_dir=runs_path,
        comparison_runs_df=comparison_frame(selected),
        comparison_category_df=comparison_category_frame(selected),
        comparison_latency_category_df=comparison_category_latency_frame(selected),
        comparison_latency_detail_df=comparison_latency_metrics_detail_frame(selected),
        comparison_category_e2e_quantiles_df=comparison_category_e2e_quantiles_frame(selected),
    )


def build_files_frame(root_dir: Path | str, selected_dirs: Iterable[Path | str]) -> pd.DataFrame:
    root = Path(root_dir).resolve(strict=False)
    selections = resolve_selected_dirs(root, selected_dirs)
    rows: list[dict[str, Any]] = []
    for directory in selections:
        for path in _walk_files(directory):
            suffix = path.suffix.lower()
            rows.append(
                {
                    "path": str(path),
                    "relative_path": _relative_posix(path, root),
                    "parent": _relative_posix(path.parent, root),
                    "filename": path.name,
                    "suffix": suffix,
                    "size_bytes": path.stat().st_size,
                    "is_binary": suffix in BINARY_SUFFIXES,
                    "artifact_type": _file_artifact_type(path),
                }
            )
    return _dataframe(rows)


def _runs_frame(root: Path, run_dirs: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        config = _read_json(run_dir / "run_config.json")
        global_metrics = _read_json(run_dir / "global_metrics.json")
        cost_metrics = _read_json(run_dir / "cost_metrics.json")
        latency_metrics = _read_json(run_dir / "latency_metrics.json")
        overall = global_metrics.get("overall_macro", {}) if isinstance(global_metrics, dict) else {}
        rows.append(
            {
                "run_id": run_dir.name,
                "run_dir": str(run_dir),
                "relative_path": _relative_posix(run_dir, root),
                "model_name": config.get("model_name"),
                "dataset": config.get("dataset"),
                "backend": config.get("inference_backend"),
                "started_at": config.get("started_at"),
                "doc_count": global_metrics.get("doc_count"),
                "category_count": global_metrics.get("category_count"),
                "key_precision": overall.get("key_precision"),
                "key_recall": overall.get("key_recall"),
                "key_f1": overall.get("key_f1"),
                "value_similarity_score": overall.get("value_similarity_score"),
                "null_hallucination_rate": overall.get("null_hallucination_rate"),
                "null_specificity": overall.get("null_specificity"),
                "cost_per_doc": cost_metrics.get("cost_per_doc"),
                "latency_mode": latency_metrics.get("latency_mode"),
                "has_predictions": (run_dir / "predictions.jsonl").exists(),
                "has_sample_metrics": (run_dir / "sample_metrics.jsonl").exists(),
            }
        )
    return _dataframe(rows)


def _global_metrics_frame(run_dirs: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        config = _read_json(run_dir / "run_config.json")
        metrics = _read_json(run_dir / "global_metrics.json")
        overall = metrics.get("overall_macro", {}) if isinstance(metrics, dict) else {}
        row = {
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "model_name": config.get("model_name"),
            "dataset": config.get("dataset"),
            "backend": config.get("inference_backend"),
            "doc_count": metrics.get("doc_count"),
            "category_count": metrics.get("category_count"),
        }
        row.update({f"overall_{key}": value for key, value in overall.items()})
        rows.append(row)
    return _dataframe(rows)


def _category_metrics_frame(run_dirs: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for run_dir in run_dirs:
        path = run_dir / "category_metrics.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame.insert(0, "run_id", run_dir.name)
        frame.insert(1, "run_dir", str(run_dir))
        _add_run_context_columns(frame, run_dir)
        frames.append(frame)
    return _concat(frames)


def _sample_metrics_frame(run_dirs: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for run_dir in run_dirs:
        path = run_dir / "sample_metrics.jsonl"
        if not path.exists():
            continue
        frame = pd.DataFrame(read_jsonl(path))
        frame.insert(0, "run_id", run_dir.name)
        frame.insert(1, "run_dir", str(run_dir))
        _add_run_context_columns(frame, run_dir)
        frames.append(frame)
    return _concat(frames)


def _predictions_frame(run_dirs: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for run_dir in run_dirs:
        path = run_dir / "predictions.jsonl"
        if not path.exists():
            continue
        rows = []
        for row in read_jsonl(path):
            metadata = row.get("metadata", {})
            usage = row.get("usage", {})
            rows.append(
                {
                    "run_id": run_dir.name,
                    "run_dir": str(run_dir),
                    "sample_id": row.get("sample_id"),
                    "pdfClaimId": row.get("pdfClaimId"),
                    "category": row.get("category"),
                    "prompt_category": row.get("prompt_category"),
                    "json_valid": row.get("json_valid"),
                    "schema_valid": row.get("schema_valid"),
                    "validation_errors": row.get("validation_errors"),
                    "raw_text": row.get("raw_text"),
                    "parsed_json": row.get("parsed_json"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                    "finish_reason": metadata.get("finish_reason"),
                    "client_e2e_latency_s": metadata.get("client_e2e_latency_s"),
                }
            )
        frame = pd.DataFrame(rows)
        _add_run_context_columns(frame, run_dir)
        frames.append(frame)
    return _concat(frames)


def _datasets_frame(root: Path, dataset_paths: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset_path in dataset_paths:
        dataset_dir = dataset_path.parent
        sample_name = dataset_dir.name
        for row in read_jsonl(dataset_path):
            image_paths = row.get("image_paths", [])
            rows.append(
                {
                    "dataset_path": str(dataset_path),
                    "dataset_dir": str(dataset_dir),
                    "sample": sample_name,
                    "sample_id": row.get("sample_id"),
                    "pdfClaimId": row.get("pdfClaimId"),
                    "category": row.get("category"),
                    "prompt_category": row.get("prompt_category"),
                    "image_count": len(image_paths) if isinstance(image_paths, list) else 0,
                    "image_paths": image_paths,
                    "ground_truth_patient_count": len(row.get("ground_truth", {}).get("patients", [])),
                    "relative_path": _relative_posix(dataset_path, root),
                }
            )
    return _dataframe(rows)


def _raw_files_frame(root: Path, raw_files: list[Path]) -> pd.DataFrame:
    rows = []
    for path in raw_files:
        relative = Path(_relative_posix(path, root))
        parts = relative.parts
        rows.append(
            {
                "path": str(path),
                "relative_path": relative.as_posix(),
                "sample": parts[1] if len(parts) > 1 and parts[0] == "raw" else None,
                "raw_category": parts[2] if len(parts) > 2 and parts[0] == "raw" else None,
                "filename": path.name,
                "suffix": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "pdfClaimId": path.stem if path.suffix.lower() == ".pdf" else None,
            }
        )
    return _dataframe(rows)


def _joined_frame(sample_df: pd.DataFrame, predictions_df: pd.DataFrame) -> pd.DataFrame:
    if sample_df.empty:
        return _dataframe([])
    if predictions_df.empty:
        return sample_df.copy()
    return sample_df.merge(
        predictions_df,
        on=["run_id", "sample_id"],
        how="left",
        suffixes=("", "_prediction"),
    )


def _discover_run_dirs(selected_dirs: list[Path]) -> list[Path]:
    run_dirs: list[Path] = []
    for selected in selected_dirs:
        for directory in _walk_dirs(selected):
            if (directory / "run_config.json").exists() and directory not in run_dirs:
                run_dirs.append(directory)
    return sorted(run_dirs)


def _discover_dataset_files(selected_dirs: list[Path]) -> list[Path]:
    return sorted(
        {
            path
            for selected in selected_dirs
            for path in _walk_files(selected)
            if path.name == "dataset.jsonl"
        }
    )


def _discover_raw_files(selected_dirs: list[Path]) -> list[Path]:
    return sorted(
        {
            path
            for selected in selected_dirs
            for path in _walk_files(selected)
            if path.suffix.lower() in RAW_SUFFIXES
        }
    )


def _filter_dirs(directories: list[Path], root: Path, include: bool, prefix: str) -> list[Path]:
    if not include:
        return []
    return [path for path in directories if _relative_posix(path, root).split("/", 1)[0] == prefix]


def _filter_files(files: list[Path], root: Path, include: bool, prefix: str) -> list[Path]:
    if not include:
        return []
    return [path for path in files if _relative_posix(path, root).split("/", 1)[0] == prefix]


def _walk_dirs(root: Path) -> Iterable[Path]:
    if not root.exists() or _should_skip_dir(root):
        return []

    directories: list[Path] = []
    for current, dirnames, _filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if not _should_skip_dir(Path(name))]
        directory = Path(current)
        if not _should_skip_dir(directory):
            directories.append(directory)
    return directories


def _walk_files(root: Path) -> Iterable[Path]:
    if not root.exists() or _should_skip_dir(root):
        return []

    files: list[Path] = []
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if not _should_skip_dir(Path(name))]
        directory = Path(current)
        if _should_skip_dir(directory):
            continue
        files.extend(directory / filename for filename in filenames)
    return files


def _artifact_types(directory: Path, direct_files: list[Path]) -> list[str]:
    names = {path.name for path in direct_files}
    suffixes = {path.suffix.lower() for path in direct_files}
    types: list[str] = []
    if names & RUN_ARTIFACT_FILES:
        types.append("run")
    if "dataset.jsonl" in names:
        types.append("processed_dataset")
    if suffixes & RAW_SUFFIXES:
        types.append("raw_files")
    if names & COMPARISON_ARTIFACT_FILES or any(path.suffix.lower() == ".png" for path in direct_files):
        types.append("plots_or_comparisons")
    return types or ["directory"]


def _file_artifact_type(path: Path) -> str:
    if path.name in RUN_ARTIFACT_FILES:
        return "run_artifact"
    if path.name == "dataset.jsonl":
        return "processed_dataset"
    if path.name in COMPARISON_ARTIFACT_FILES:
        return "comparison_summary"
    if path.suffix.lower() in {".pdf", ".csv"}:
        return "raw_or_tabular"
    if path.suffix.lower() in BINARY_SUFFIXES:
        return "binary_asset"
    return "file"


def _include_directory(
    relative_path: str,
    include_runs: bool,
    include_processed: bool,
    include_raw: bool,
) -> bool:
    top = relative_path.split("/", 1)[0]
    if top == "runs":
        return include_runs
    if top == "processed":
        return include_processed
    if top == "raw":
        return include_raw
    return relative_path == "."


def _recursive_file_count(directory: Path) -> int:
    return sum(1 for _path in _walk_files(directory))


def _resolve_selected_path(root: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.resolve(strict=False)
    root_relative = (root / candidate).resolve(strict=False)
    data_relative = (root.parent / candidate).resolve(strict=False)
    if data_relative.exists() and _is_relative_to(data_relative, root):
        return data_relative
    return root_relative


def _add_run_context_columns(frame: pd.DataFrame, run_dir: Path) -> None:
    config = _read_json(run_dir / "run_config.json")
    frame.insert(2, "model_name", config.get("model_name"))
    frame.insert(3, "dataset", config.get("dataset"))
    frame.insert(4, "backend", config.get("inference_backend"))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = orjson.loads(path.read_bytes())
    except orjson.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return _dataframe([])
    return pd.concat(frames, ignore_index=True, sort=False)


def _dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _relative_posix(path: Path, root: Path) -> str:
    try:
        relative = path.resolve(strict=False).relative_to(root)
    except ValueError:
        return str(path)
    return "." if str(relative) == "." else relative.as_posix()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _should_skip_dir(path: Path) -> bool:
    return any(part in SKIPPED_DIR_NAMES or part.startswith(".") for part in path.parts)
