from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import pytest

from claimbench.use_cases.data_explorer import (
    discover_selectable_directories,
    load_data_explorer_bundle,
    resolve_data_root,
    resolve_selected_dirs,
)


def test_resolve_root_defaults_under_data(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()

    resolved = resolve_data_root("data", repo_root=tmp_path)

    assert resolved == data_root.resolve()


def test_selected_paths_outside_root_are_rejected(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError, match="must stay under"):
        resolve_selected_dirs(data_root, [outside])


def test_discovers_directories_and_skips_hidden_cache_dirs(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    (data_root / "runs" / "run-a").mkdir(parents=True)
    (data_root / "processed" / "sample-b").mkdir(parents=True)
    (data_root / ".pytest_cache" / "ignored").mkdir(parents=True)

    frame = discover_selectable_directories("data", repo_root=tmp_path)

    assert "runs" in set(frame["relative_path"])
    assert "processed/sample-b" in set(frame["relative_path"])
    assert not frame["relative_path"].astype(str).str.contains(".pytest_cache", regex=False).any()


def test_loads_run_artifacts_processed_dataset_and_raw_inventory(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    run_dir = data_root / "runs" / "model-a_sample-b_20260101_000000"
    processed_dir = data_root / "processed" / "sample-b"
    raw_dir = data_root / "raw" / "sample-b" / "CMS-1500"
    run_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)

    _write_run(run_dir)
    _write_jsonl(
        processed_dir / "dataset.jsonl",
        [
            {
                "sample_id": "cms-1500_doc1",
                "pdfClaimId": "doc1",
                "category": "cms-1500",
                "prompt_category": "cms-1500",
                "image_paths": ["data/processed/sample-b/rendered/cms-1500/doc1/page_1.png"],
                "ground_truth": {"patients": [{"firstName": "Ada"}]},
            }
        ],
    )
    (raw_dir / "doc1.pdf").write_bytes(b"%PDF")
    (raw_dir / "rows.csv").write_text("pdfClaimId,documentClass\n")

    bundle = load_data_explorer_bundle(
        "data",
        repo_root=tmp_path,
        selected_dirs=[
            "runs/model-a_sample-b_20260101_000000",
            "processed/sample-b",
            "raw/sample-b",
        ],
    )

    assert bundle.runs_df["run_id"].tolist() == ["model-a_sample-b_20260101_000000"]
    assert bundle.global_df["overall_key_f1"].item() == 0.8
    assert bundle.category_df["category"].tolist() == ["cms-1500"]
    assert bundle.sample_df["sample_id"].tolist() == ["cms-1500_doc1"]
    assert bundle.predictions_df["schema_valid"].tolist() == [True]
    assert bundle.datasets_df["image_count"].tolist() == [1]
    assert set(bundle.raw_files_df["suffix"]) == {".pdf", ".csv"}
    assert bundle.joined_df["raw_text"].tolist() == ['{"vendor": null}']


def test_missing_optional_files_return_empty_frames(tmp_path: Path) -> None:
    run_dir = tmp_path / "data" / "runs" / "partial"
    run_dir.mkdir(parents=True)
    _write_json(run_dir / "run_config.json", {"model_name": "model-a"})

    bundle = load_data_explorer_bundle("data", repo_root=tmp_path, selected_dirs=["runs/partial"])

    assert bundle.runs_df["run_id"].tolist() == ["partial"]
    assert bundle.sample_df.empty
    assert bundle.predictions_df.empty
    assert bundle.category_df.empty


def _write_run(run_dir: Path) -> None:
    _write_json(
        run_dir / "run_config.json",
        {
            "model_name": "model-a",
            "dataset": "sample-b",
            "inference_backend": "openai_vllm",
            "started_at": "2026-01-01T00:00:00+00:00",
        },
    )
    _write_json(
        run_dir / "global_metrics.json",
        {
            "doc_count": 1,
            "category_count": 1,
            "overall_macro": {
                "key_precision": 0.9,
                "key_recall": 0.7,
                "key_f1": 0.8,
                "value_similarity_score": 0.6,
            },
        },
    )
    _write_json(run_dir / "latency_metrics.json", {"latency_mode": "openai_vllm_server_metrics"})
    _write_json(run_dir / "cost_metrics.json", {"cost_per_doc": 0.01})
    (run_dir / "category_metrics.csv").write_text(
        "key_precision,key_recall,key_f1,value_similarity_score,category,doc_count,tp,fp,fn\n"
        "0.9,0.7,0.8,0.6,cms-1500,1,8,1,3\n"
    )
    _write_jsonl(
        run_dir / "sample_metrics.jsonl",
        [
            {
                "sample_id": "cms-1500_doc1",
                "category": "cms-1500",
                "json_valid": True,
                "schema_valid": True,
                "key_f1": 0.8,
                "value_similarity_score": 0.6,
            }
        ],
    )
    _write_jsonl(
        run_dir / "predictions.jsonl",
        [
            {
                "sample_id": "cms-1500_doc1",
                "category": "cms-1500",
                "json_valid": True,
                "schema_valid": True,
                "raw_text": '{"vendor": null}',
                "parsed_json": {"vendor": None},
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "metadata": {"finish_reason": "stop", "client_e2e_latency_s": 1.2},
            }
        ],
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes(b"".join(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE) for row in rows))
