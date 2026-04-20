from __future__ import annotations

from pathlib import Path

import orjson
import pandas as pd

from claimbench.use_cases.run_quality import evaluate_prediction_file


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
                    "patients": [],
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
                    "patients": [],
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


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_bytes(b"".join(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE) for row in rows))
