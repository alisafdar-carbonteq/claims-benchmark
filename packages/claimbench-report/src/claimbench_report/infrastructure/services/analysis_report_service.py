from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any, Sequence

import orjson

from claimbench_core.infrastructure.services.run_suites import resolve_runs_suite_dir
from claimbench_core.infrastructure.services.samples import DEFAULT_SAMPLE_NAME, sample_dataset_path
from claimbench_report.infrastructure.services.comparison_plot_service import discover_complete_runs


REPORT_CONFIG_FILENAME = "report_config.json"
REPORT_NOTEBOOK_FILENAME = "analysis_report.py"
SELECTION_POLICY = "latest_per_variant_per_bundle"


@dataclass(frozen=True)
class ReportBundle:
    label: str
    path: Path


def generate_analysis_report(
    *,
    runs_suites: Sequence[str | Path],
    data_root: str | Path = "data",
    output_dir: str | Path | None = None,
    title: str | None = None,
    sample: str | None = None,
    dataset_path: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    if not runs_suites:
        runs_suites = [DEFAULT_SAMPLE_NAME]

    suite_dirs = [
        resolve_runs_suite_dir(data_root, suite, default_suite=DEFAULT_SAMPLE_NAME)
        for suite in runs_suites
    ]
    if len(suite_dirs) > 1 and output_dir is None:
        raise ValueError("--output-dir is required when generating a report for multiple suites")

    report_dir = Path(output_dir).resolve(strict=False) if output_dir is not None else suite_dirs[0]
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / REPORT_NOTEBOOK_FILENAME
    if report_path.exists() and not overwrite:
        raise FileExistsError(f"{report_path} already exists. Use --overwrite to replace it.")

    config_path = report_dir / REPORT_CONFIG_FILENAME
    existing_config = _read_json(config_path) if config_path.exists() else {}
    should_write_config = overwrite or not config_path.exists()
    report_config = _report_config(
        report_dir=report_dir,
        suite_dirs=suite_dirs,
        data_root=Path(data_root),
        existing_config=existing_config,
        title=title,
        sample=sample,
        dataset_path=dataset_path,
    )
    if should_write_config:
        _write_json(config_path, report_config)

    report_path.write_text(_template_source())
    return report_path


def _report_config(
    *,
    report_dir: Path,
    suite_dirs: list[Path],
    data_root: Path,
    existing_config: dict[str, Any],
    title: str | None,
    sample: str | None,
    dataset_path: str | Path | None,
) -> dict[str, Any]:
    inferred_sample = sample or _string_or_none(existing_config.get("sample")) or _infer_sample(suite_dirs)
    resolved_dataset_path = (
        str(dataset_path)
        if dataset_path is not None
        else _string_or_none(existing_config.get("dataset_path"))
        or str(sample_dataset_path(data_root, inferred_sample))
    )
    bundles = [
        ReportBundle(
            label=_bundle_label(suite_dir, existing_config if len(suite_dirs) == 1 else {}),
            path=suite_dir,
        )
        for suite_dir in suite_dirs
    ]
    default_title = (
        _string_or_none(existing_config.get("title"))
        or _title_from_suite(suite_dirs[0])
        if len(suite_dirs) == 1
        else "ClaimBench Run Suite Comparison"
    )
    config: dict[str, Any] = {
        "title": title or default_title,
        "sample": inferred_sample,
        "dataset_path": resolved_dataset_path,
        "data_root": str(data_root),
        "bundle_label": bundles[0].label,
        "bundle_paths": [_relative_path(bundle.path, report_dir) for bundle in bundles],
        "bundles": [
            {"label": bundle.label, "path": _relative_path(bundle.path, report_dir)}
            for bundle in bundles
        ],
        "selection_policy": SELECTION_POLICY,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return config


def _bundle_label(suite_dir: Path, existing_config: dict[str, Any]) -> str:
    configured = _string_or_none(existing_config.get("bundle_label"))
    if configured:
        return configured
    return suite_dir.name


def _infer_sample(suite_dirs: list[Path]) -> str:
    for suite_dir in suite_dirs:
        for run in discover_complete_runs(suite_dir):
            value = run.run_config.get("dataset")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return DEFAULT_SAMPLE_NAME


def _title_from_suite(suite_dir: Path) -> str:
    return f"ClaimBench Report - {suite_dir.name}"


def _relative_path(path: Path, base: Path) -> str:
    try:
        return path.resolve(strict=False).relative_to(base.resolve(strict=False)).as_posix()
    except ValueError:
        import os

        return os.path.relpath(path.resolve(strict=False), base.resolve(strict=False))


def _string_or_none(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _template_source() -> str:
    return (
        resources.files("claimbench_report.infrastructure.services")
        .joinpath("analysis_report_template.py")
        .read_text()
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = orjson.loads(path.read_bytes())
    except (OSError, orjson.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE))
