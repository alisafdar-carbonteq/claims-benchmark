from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from claimbench.adapters.inference.response_parser import parse_model_response
from claimbench.adapters.scoring.aggregates import NULL_FIELD_METRIC_COLUMNS, aggregate_sample_metrics
from claimbench.adapters.scoring.quality import score_prediction
from claimbench.utils.jsonl import append_jsonl, read_jsonl


def evaluate_prediction_file(
    *,
    dataset_path: Path | str,
    predictions_path: Path | str,
    output_dir: Path | str,
) -> Path:
    samples = {row["sample_id"]: row for row in read_jsonl(dataset_path)}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sample_metrics: list[dict[str, Any]] = []

    sample_metrics_path = output / "sample_metrics.jsonl"
    if sample_metrics_path.exists():
        sample_metrics_path.unlink()

    for prediction in read_jsonl(predictions_path):
        sample_id = prediction["sample_id"]
        sample = samples[sample_id]
        parsed_json = prediction.get("parsed_json")
        schema_valid = bool(prediction.get("schema_valid"))

        if parsed_json is None and prediction.get("raw_text"):
            parsed = parse_model_response(str(prediction["raw_text"]))
            parsed_json = parsed.parsed_json
            schema_valid = parsed.schema_valid

        quality = score_prediction(
            prediction=parsed_json if schema_valid else None,
            ground_truth=sample["ground_truth"],
        )
        row = {
            "sample_id": sample_id,
            "pdfClaimId": sample.get("pdfClaimId"),
            "category": sample.get("category"),
            "json_valid": bool(prediction.get("json_valid")),
            "schema_valid": schema_valid,
            **quality.to_dict(),
        }
        append_jsonl(sample_metrics_path, row)
        sample_metrics.append(row)

    aggregation = aggregate_sample_metrics(sample_metrics)
    pd.DataFrame(aggregation.category_rows).to_csv(output / "category_metrics.csv", index=False)
    pd.DataFrame(
        aggregation.null_field_rows,
        columns=NULL_FIELD_METRIC_COLUMNS,
    ).to_csv(output / "null_field_metrics.csv", index=False)
    (output / "global_metrics.json").write_text(
        __import__("json").dumps(aggregation.global_metrics, indent=2),
        encoding="utf-8",
    )
    return output
