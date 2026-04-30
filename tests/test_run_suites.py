from __future__ import annotations

from pathlib import Path

import pytest

from claimbench_core.infrastructure.services.run_suites import comparison_plots_dir_for_suite, resolve_runs_suite_dir


def test_resolve_runs_suite_defaults_under_data_runs(tmp_path: Path) -> None:
    suite = resolve_runs_suite_dir(tmp_path / "data", None, default_suite="sample-b")

    assert suite == (tmp_path / "data" / "runs" / "sample-b").resolve()


def test_resolve_runs_suite_accepts_relative_suite_name(tmp_path: Path) -> None:
    suite = resolve_runs_suite_dir(
        tmp_path / "data",
        "sample-b-prompt-v1-null-metrics",
        default_suite="sample-b",
    )

    assert suite == (
        tmp_path / "data" / "runs" / "sample-b-prompt-v1-null-metrics"
    ).resolve()


def test_resolve_runs_suite_accepts_path_already_under_runs(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    expected = (data_root / "runs" / "sample-b-prompt-v1-null-metrics").resolve()

    suite = resolve_runs_suite_dir(data_root, expected, default_suite="sample-b")

    assert suite == expected


def test_resolve_runs_suite_rejects_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Run suite must resolve under"):
        resolve_runs_suite_dir(tmp_path / "data", "../outside", default_suite="sample-b")


def test_comparison_plots_dir_for_suite() -> None:
    assert comparison_plots_dir_for_suite("data/runs/sample-b").as_posix() == (
        "data/runs/sample-b/comparison_plots"
    )
