from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import pytest

from claimbench.use_cases.generate_analysis_report import (
    REPORT_CONFIG_FILENAME,
    REPORT_NOTEBOOK_FILENAME,
    generate_analysis_report,
)


def test_generate_analysis_report_writes_notebook_and_manifest(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    suite = data_root / "runs" / "sample-b-prompt-v0-no-hal-metrics"
    _write_run(suite / "model-a_sample-b_20260101_000000", model_name="model-a")

    output = generate_analysis_report(
        runs_suites=["sample-b-prompt-v0-no-hal-metrics"],
        data_root=data_root,
    )

    assert output == suite / REPORT_NOTEBOOK_FILENAME
    assert output.exists()
    assert "mo.ui.table" in output.read_text()
    assert "pagination=False" in output.read_text()
    config = _read_json(suite / REPORT_CONFIG_FILENAME)
    assert config["sample"] == "sample-b"
    assert config["bundle_paths"] == ["."]
    assert config["bundles"] == [
        {"label": "sample-b-prompt-v0-no-hal-metrics", "path": "."}
    ]
    assert config["selection_policy"] == "latest_per_variant_per_bundle"


def test_generate_analysis_report_preserves_existing_manifest_without_overwrite(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    suite = data_root / "runs" / "suite"
    _write_run(suite / "model-a_sample-b_20260101_000000", model_name="model-a")
    _write_json(
        suite / REPORT_CONFIG_FILENAME,
        {
            "title": "Existing Title",
            "sample": "sample-b",
            "dataset_path": "data/processed/sample-b/dataset.jsonl",
            "bundle_label": "existing label",
            "bundle_paths": ["."],
            "selection_policy": "latest_per_variant_per_bundle",
        },
    )

    generate_analysis_report(runs_suites=["suite"], data_root=data_root)

    config = _read_json(suite / REPORT_CONFIG_FILENAME)
    assert config["title"] == "Existing Title"
    assert config["bundle_label"] == "existing label"


def test_generate_analysis_report_requires_overwrite_for_existing_report(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    suite = data_root / "runs" / "suite"
    _write_run(suite / "model-a_sample-b_20260101_000000", model_name="model-a")
    (suite / REPORT_NOTEBOOK_FILENAME).write_text("# existing\n")

    with pytest.raises(FileExistsError, match="Use --overwrite"):
        generate_analysis_report(runs_suites=["suite"], data_root=data_root)


def test_generate_analysis_report_requires_output_dir_for_multiple_suites(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _write_run(data_root / "runs" / "suite-a" / "model-a_sample-b_20260101_000000")
    _write_run(data_root / "runs" / "suite-b" / "model-a_sample-b_20260101_000000")

    with pytest.raises(ValueError, match="--output-dir is required"):
        generate_analysis_report(runs_suites=["suite-a", "suite-b"], data_root=data_root)


def test_generate_analysis_report_writes_multi_suite_manifest(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    output_dir = data_root / "runs" / "suite-comparison"
    _write_run(data_root / "runs" / "suite-a" / "model-a_sample-b_20260101_000000")
    _write_run(data_root / "runs" / "suite-b" / "model-a_sample-b_20260101_000000")

    output = generate_analysis_report(
        runs_suites=["suite-a", "suite-b"],
        data_root=data_root,
        output_dir=output_dir,
        title="Suite A vs Suite B",
    )

    assert output == output_dir / REPORT_NOTEBOOK_FILENAME
    config = _read_json(output_dir / REPORT_CONFIG_FILENAME)
    assert config["title"] == "Suite A vs Suite B"
    assert config["bundle_paths"] == ["../suite-a", "../suite-b"]
    assert config["bundles"] == [
        {"label": "suite-a", "path": "../suite-a"},
        {"label": "suite-b", "path": "../suite-b"},
    ]


def _write_run(run_dir: Path, *, model_name: str = "model-a") -> None:
    _write_json(
        run_dir / "run_config.json",
        {"model_name": model_name, "inference_backend": "openai_vllm", "dataset": "sample-b"},
    )
    _write_json(
        run_dir / "global_metrics.json",
        {
            "overall_macro": {
                "key_precision": 1.0,
                "key_recall": 1.0,
                "key_f1": 1.0,
                "value_similarity_score": 1.0,
            }
        },
    )
    _write_json(
        run_dir / "latency_metrics.json",
        {"server_e2e_latency_s": {"count": 1, "p50": 1.0, "p90": 1.0, "p95": 1.0}},
    )
    _write_json(run_dir / "cost_metrics.json", {"cost_per_doc": 0.1})


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2))


def _read_json(path: Path) -> dict[str, Any]:
    return orjson.loads(path.read_bytes())
