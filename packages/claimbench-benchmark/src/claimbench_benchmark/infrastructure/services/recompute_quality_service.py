from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from claimbench_benchmark.infrastructure.services.claim_json_response_parser import parse_model_response
from claimbench_benchmark.infrastructure.services.scoring_aggregates import NULL_FIELD_METRIC_COLUMNS, aggregate_sample_metrics
from claimbench_benchmark.infrastructure.services.claim_scorer import score_prediction
from claimbench_core.utils.jsonl import append_jsonl, read_jsonl


TOKEN_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "billable_output_tokens",
    "thinking_tokens",
)
SERVER_METRIC_FIELDS = (
    "server_e2e_latency_s",
    "server_ttft_s",
    "server_queue_s",
    "server_prefill_s",
    "server_decode_s",
    "server_time_per_output_token_s",
    "server_metrics_ambiguous",
)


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
    parsed_prediction_rows: list[dict[str, Any]] = []

    sample_metrics_path = output / "sample_metrics.jsonl"
    if sample_metrics_path.exists():
        sample_metrics_path.unlink()

    for prediction in read_jsonl(predictions_path):
        sample_id = prediction["sample_id"]
        sample = samples[sample_id]
        parsed_json = prediction.get("parsed_json")
        json_valid = bool(prediction.get("json_valid"))
        schema_valid = bool(prediction.get("schema_valid"))
        json_cleanup_applied = bool(prediction.get("json_cleanup_applied"))
        json_cleanup_reason = prediction.get("json_cleanup_reason")
        validation_errors = prediction.get("validation_errors") or []

        if parsed_json is None and prediction.get("raw_text"):
            parsed = parse_model_response(str(prediction["raw_text"]))
            parsed_json = parsed.parsed_json
            json_valid = parsed.json_valid
            schema_valid = parsed.schema_valid
            json_cleanup_applied = parsed.json_cleanup_applied
            json_cleanup_reason = parsed.json_cleanup_reason
            validation_errors = parsed.validation_errors

        quality = score_prediction(
            prediction=parsed_json,
            ground_truth=sample["ground_truth"],
        )
        parsed_prediction_rows.append(
            {
                "sample_id": sample_id,
                "pdfClaimId": sample.get("pdfClaimId"),
                "category": sample.get("category"),
                "prompt_category": prediction.get(
                    "prompt_category",
                    sample.get("prompt_category", sample.get("category")),
                ),
                "json_valid": json_valid,
                "schema_valid": schema_valid,
                "json_cleanup_applied": json_cleanup_applied,
                "json_cleanup_reason": json_cleanup_reason,
                "prediction": parsed_json,
                "validation_errors": validation_errors,
            }
        )
        row = {
            "sample_id": sample_id,
            "pdfClaimId": sample.get("pdfClaimId"),
            "category": sample.get("category"),
            "prompt_category": prediction.get(
                "prompt_category",
                sample.get("prompt_category", sample.get("category")),
            ),
            "json_valid": json_valid,
            "schema_valid": schema_valid,
            "json_cleanup_applied": json_cleanup_applied,
            "json_cleanup_reason": json_cleanup_reason,
            **_prediction_observability_fields(prediction),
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
        json.dumps(aggregation.global_metrics, indent=2),
        encoding="utf-8",
    )
    (output / "parsed_predictions.json").write_text(
        json.dumps(
            {
                "doc_count": len(parsed_prediction_rows),
                "predictions": parsed_prediction_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def _prediction_observability_fields(prediction: dict[str, Any]) -> dict[str, Any]:
    usage = prediction.get("usage")
    metadata = prediction.get("metadata")
    server_metrics = prediction.get("server_metrics")
    usage = usage if isinstance(usage, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    server_metrics = server_metrics if isinstance(server_metrics, dict) else {}

    fields: dict[str, Any] = {}
    for field in TOKEN_FIELDS:
        if field in usage:
            fields[field] = usage.get(field)
    if "thoughts_tokens" in usage and "thinking_tokens" not in fields:
        fields["thinking_tokens"] = usage.get("thoughts_tokens")

    for field in SERVER_METRIC_FIELDS:
        if field in server_metrics:
            fields[field] = server_metrics.get(field)
    if "client_e2e_latency_s" in metadata:
        fields["client_e2e_latency_s"] = metadata.get("client_e2e_latency_s")
    return fields
