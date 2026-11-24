from __future__ import annotations

from pathlib import Path

import orjson
import pandas as pd

from claimbench.use_cases.run_quality import evaluate_prediction_file


VALID_PATIENTS = [{"services": [{"charge": 100}]}]


def test_run_quality_writes_null_field_metrics_csv(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    output_dir = tmp_path / "quality"

    _write_jsonl(
        dataset_path,
        [
            {
                "sample_id": "doc1",
                "pdfClaimId": "doc1",
                "category": "cms-1500",
                "ground_truth": {
                    "vendor": "Vendor",
                    "facility": None,
                    "patients": VALID_PATIENTS,
                },
            }
        ],
    )
    _write_jsonl(
        predictions_path,
        [
            {
                "sample_id": "doc1",
                "json_valid": True,
                "schema_valid": True,
                "parsed_json": {
                    "vendor": "Vendor",
                    "facility": "Random Facility",
                    "patients": VALID_PATIENTS,
                },
            }
        ],
    )

    evaluate_prediction_file(
        dataset_path=dataset_path,
        predictions_path=predictions_path,
        output_dir=output_dir,
    )

    frame = pd.read_csv(output_dir / "null_field_metrics.csv")
    row = frame.iloc[0]
    assert row["category"] == "cms-1500"
    assert row["field"] == "facility"
    assert row["null_expected_count"] == 1
    assert row["null_hallucination_count"] == 1
    assert row["null_hallucination_rate"] == 1.0


def test_run_quality_scores_json_valid_schema_invalid_predictions(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    output_dir = tmp_path / "quality"

    _write_jsonl(
        dataset_path,
        [
            {
                "sample_id": "doc1",
                "pdfClaimId": "doc1",
                "category": "cms-1450",
                "ground_truth": {
                    "vendor": "Vendor",
                    "facility": None,
                    "patients": [{"services": [{"cptCode": None, "charge": 1000}]}],
                },
            }
        ],
    )
    _write_jsonl(
        predictions_path,
        [
            {
                "sample_id": "doc1",
                "json_valid": True,
                "schema_valid": False,
                "parsed_json": {
                    "vendor": "Vendor",
                    "facility": None,
                    "patients": [{"services": [{"cptCode": "0250", "charge": 1000}]}],
                },
            }
        ],
    )

    evaluate_prediction_file(
        dataset_path=dataset_path,
        predictions_path=predictions_path,
        output_dir=output_dir,
    )

    metrics = [orjson.loads(line) for line in (output_dir / "sample_metrics.jsonl").read_bytes().splitlines()]
    row = metrics[0]
    assert row["schema_valid"] is False
    assert row["tp"] == 2
    assert row["fp"] == 1
    assert row["null_hallucination_count"] == 1
    parsed_predictions = orjson.loads((output_dir / "parsed_predictions.json").read_bytes())
    parsed_row = parsed_predictions["predictions"][0]
    assert parsed_row["schema_valid"] is False
    assert parsed_row["prediction"]["patients"][0]["services"][0]["cptCode"] == "0250"


def test_run_quality_scores_predictions_recovered_from_trailing_fence(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    output_dir = tmp_path / "quality"

    _write_jsonl(
        dataset_path,
        [
            {
                "sample_id": "doc1",
                "pdfClaimId": "doc1",
                "category": "cms-1500",
                "ground_truth": {
                    "vendor": "Vendor",
                    "patients": VALID_PATIENTS,
                },
            }
        ],
    )
    _write_jsonl(
        predictions_path,
        [
            {
                "sample_id": "doc1",
                "json_valid": False,
                "schema_valid": False,
                "raw_text": '{"vendor":"Vendor","patients":[{"services":[{"charge":100}]}]}\n```',
                "parsed_json": None,
            }
        ],
    )

    evaluate_prediction_file(
        dataset_path=dataset_path,
        predictions_path=predictions_path,
        output_dir=output_dir,
    )

    metrics = [orjson.loads(line) for line in (output_dir / "sample_metrics.jsonl").read_bytes().splitlines()]
    row = metrics[0]
    assert row["json_valid"] is False
    assert row["schema_valid"] is True
    assert row["json_cleanup_applied"] is True
    assert row["tp"] == 2
    parsed_predictions = orjson.loads((output_dir / "parsed_predictions.json").read_bytes())
    parsed_row = parsed_predictions["predictions"][0]
    assert parsed_row["json_valid"] is False
    assert parsed_row["schema_valid"] is True
    assert parsed_row["json_cleanup_applied"] is True
    assert parsed_row["prediction"]["vendor"] == "Vendor"


def test_run_quality_preserves_prediction_latency_fields(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    output_dir = tmp_path / "quality"

    _write_jsonl(
        dataset_path,
        [
            {
                "sample_id": "doc1",
                "pdfClaimId": "doc1",
                "category": "cms-1500",
                "prompt_category": "cms-1500",
                "ground_truth": {
                    "vendor": "Vendor",
                    "patients": VALID_PATIENTS,
                },
            }
        ],
    )
    _write_jsonl(
        predictions_path,
        [
            {
                "sample_id": "doc1",
                "prompt_category": "cms-1500",
                "json_valid": True,
                "schema_valid": True,
                "parsed_json": {
                    "vendor": "Vendor",
                    "patients": VALID_PATIENTS,
                },
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "billable_output_tokens": 20,
                    "thoughts_tokens": 5,
                },
                "metadata": {"client_e2e_latency_s": 1.25},
                "server_metrics": {
                    "server_e2e_latency_s": None,
                    "server_metrics_ambiguous": False,
                },
            }
        ],
    )

    evaluate_prediction_file(
        dataset_path=dataset_path,
        predictions_path=predictions_path,
        output_dir=output_dir,
    )

    metrics = [orjson.loads(line) for line in (output_dir / "sample_metrics.jsonl").read_bytes().splitlines()]
    row = metrics[0]
    assert row["prompt_category"] == "cms-1500"
    assert row["prompt_tokens"] == 10
    assert row["completion_tokens"] == 20
    assert row["thinking_tokens"] == 5
    assert row["server_e2e_latency_s"] is None
    assert row["server_metrics_ambiguous"] is False
    assert row["client_e2e_latency_s"] == 1.25


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_bytes(b"".join(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE) for row in rows))
