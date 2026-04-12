from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import orjson
import pandas as pd

from claimbench.adapters.dataset.jsonl_repository import JsonlDatasetRepository
from claimbench.adapters.inference.openai_vllm_client import OpenAIVLLMClient
from claimbench.adapters.inference.prompt_builder import PromptBuilder
from claimbench.adapters.inference.response_parser import parse_model_response
from claimbench.adapters.observability.cost import CostInputs, compute_cost_metrics
from claimbench.adapters.observability.vllm_metrics import (
    diff_single_request,
    fetch_metrics_text,
    parse_metric_snapshot,
    summarize_latency,
)
from claimbench.adapters.scoring.aggregates import aggregate_sample_metrics
from claimbench.adapters.scoring.quality import score_prediction
from claimbench.config.settings import Settings
from claimbench.use_cases.generate_plots import generate_plots
from claimbench.utils.jsonl import append_jsonl


def run_benchmark(
    settings: Settings,
    *,
    dataset_path: Path | str | None = None,
    run_dir: Path | str | None = None,
    limit: int | None = None,
) -> Path:
    settings.require_runpod()
    settings.require_vllm_metrics()
    started_at = datetime.now(timezone.utc)
    output_dir = Path(run_dir or _default_run_dir(settings.data_root, started_at))
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = JsonlDatasetRepository(dataset_path or settings.processed_dataset_path)
    prompt_builder = PromptBuilder()
    sample_metrics: list[dict[str, Any]] = []
    latency_records: list[dict[str, Any]] = []
    parsed_prediction_rows: list[dict[str, Any]] = []
    total_output_tokens = 0

    _write_json(
        output_dir / "run_config.json",
        {
            "model_name": settings.model_name,
            "dataset_path": str(dataset.dataset_path),
            "run_dir": str(output_dir),
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "use_vllm_json_guardrail": settings.use_vllm_json_guardrail,
            "qianfan_thinking_mode": settings.qianfan_thinking_mode,
            "qianfan_thinking_active": _qianfan_thinking_active(settings),
            "started_at": started_at.isoformat(),
        },
    )

    with OpenAIVLLMClient(settings) as client:
        for index, sample in enumerate(dataset.iter_samples(), start=1):
            if limit is not None and index > limit:
                break

            sample_id = str(sample["sample_id"])
            category = str(sample["category"])
            prompt = _apply_model_prompt_mode(prompt_builder.build_prompt(category), settings)
            image_paths = [Path(path) for path in sample.get("image_paths", [])]

            before_metrics = _metrics_snapshot(settings)
            model_response = client.complete(
                prompt=prompt,
                image_paths=image_paths,
                request_id=sample_id,
            )
            after_metrics = _metrics_snapshot(settings)
            server_metrics = diff_single_request(before_metrics, after_metrics)
            latency_records.append(server_metrics)

            parsed = parse_model_response(model_response.raw_text)
            quality = score_prediction(
                prediction=parsed.parsed_json if parsed.schema_valid else None,
                ground_truth=sample["ground_truth"],
            )
            completion_tokens = int(model_response.usage.get("completion_tokens") or 0)
            total_output_tokens += completion_tokens

            prediction_row = {
                "sample_id": sample_id,
                "pdfClaimId": sample.get("pdfClaimId"),
                "category": category,
                "request_id": model_response.request_id,
                "raw_text": parsed.raw_text,
                "parsed_json": parsed.parsed_json,
                "json_valid": parsed.json_valid,
                "schema_valid": parsed.schema_valid,
                "validation_errors": parsed.validation_errors,
                "usage": model_response.usage,
                "metadata": model_response.metadata,
                "server_metrics": server_metrics,
            }
            append_jsonl(output_dir / "predictions.jsonl", prediction_row)

            parsed_prediction_rows.append(
                {
                    "sample_id": sample_id,
                    "pdfClaimId": sample.get("pdfClaimId"),
                    "category": category,
                    "json_valid": parsed.json_valid,
                    "schema_valid": parsed.schema_valid,
                    "prediction": parsed.parsed_json,
                    "validation_errors": parsed.validation_errors,
                }
            )

            metric_row = {
                "sample_id": sample_id,
                "pdfClaimId": sample.get("pdfClaimId"),
                "category": category,
                "json_valid": parsed.json_valid,
                "schema_valid": parsed.schema_valid,
                "completion_tokens": completion_tokens,
                **quality.to_dict(),
                **server_metrics,
                "client_e2e_latency_s": model_response.metadata["client_e2e_latency_s"],
            }
            append_jsonl(output_dir / "sample_metrics.jsonl", metric_row)
            sample_metrics.append(metric_row)

    ended_at = datetime.now(timezone.utc)
    aggregation = aggregate_sample_metrics(sample_metrics)
    pd.DataFrame(aggregation.category_rows).to_csv(output_dir / "category_metrics.csv", index=False)
    _write_json(output_dir / "global_metrics.json", aggregation.global_metrics)
    _write_json(
        output_dir / "parsed_predictions.json",
        {
            "doc_count": len(parsed_prediction_rows),
            "predictions": parsed_prediction_rows,
        },
    )

    latency_summary = summarize_latency(latency_records)
    _write_json(output_dir / "latency_metrics.json", latency_summary)

    cost_metrics = compute_cost_metrics(
        CostInputs(
            pod_compute_seconds=(ended_at - started_at).total_seconds(),
            pod_rate_per_second=settings.pod_rate_per_second,
            storage_proration_usd=settings.storage_proration_usd,
            total_docs=len(sample_metrics),
            total_output_tokens=total_output_tokens,
            model_name=settings.model_name,
            pod_gpu_sku=settings.pod_gpu_sku,
            pod_region=settings.pod_region,
            pod_id=settings.pod_id,
            started_at=started_at,
            ended_at=ended_at,
        )
    )
    _write_json(output_dir / "cost_metrics.json", cost_metrics)
    generate_plots(output_dir)
    return output_dir


def _metrics_snapshot(settings: Settings) -> dict[str, Any]:
    text = fetch_metrics_text(
        settings.vllm_metrics_url,
        timeout_seconds=min(settings.request_timeout_seconds, 10.0),
    )
    return parse_metric_snapshot(text)


def _apply_model_prompt_mode(prompt: str, settings: Settings) -> str:
    if _qianfan_thinking_active(settings):
        return f"{prompt.rstrip()}<think>"
    return prompt


def _qianfan_thinking_active(settings: Settings) -> bool:
    return settings.qianfan_thinking_mode and "qianfan-ocr" in settings.model_name.lower()


def _default_run_dir(data_root: str, started_at: datetime) -> Path:
    run_id = started_at.strftime("%Y%m%d_%H%M%S")
    return Path(data_root) / "runs" / run_id


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2))
