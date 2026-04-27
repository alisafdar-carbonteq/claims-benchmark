from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import orjson
import pandas as pd

from claimbench.adapters.dataset.jsonl_repository import JsonlDatasetRepository
from claimbench.adapters.inference.google_genai_client import GoogleGenAIClient
from claimbench.adapters.inference.openai_vllm_client import OpenAIVLLMClient
from claimbench.adapters.inference.prompt_builder import PromptBuilder
from claimbench.adapters.inference.response_parser import parse_model_response
from claimbench.adapters.observability.cost import (
    CostInputs,
    GoogleGenAICostInputs,
    compute_cost_metrics,
    compute_google_genai_cost_metrics,
)
from claimbench.adapters.observability.vllm_metrics import (
    diff_single_request,
    fetch_metrics_text,
    parse_metric_snapshot,
    summarize_client_latency,
    summarize_server_latency,
)
from claimbench.adapters.scoring.aggregates import NULL_FIELD_METRIC_COLUMNS, aggregate_sample_metrics
from claimbench.adapters.scoring.quality import score_prediction
from claimbench.config.run_suites import resolve_runs_suite_dir
from claimbench.config.settings import Settings
from claimbench.use_cases.generate_plots import generate_plots
from claimbench.utils.jsonl import append_jsonl


OPENAI_VLLM_BACKEND = "openai_vllm"
GOOGLE_GENAI_BACKEND = "google_genai"
TOKEN_TOTAL_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "billable_output_tokens",
    "thinking_tokens",
)


def run_benchmark(
    settings: Settings,
    *,
    dataset_path: Path | str | None = None,
    run_dir: Path | str | None = None,
    runs_suite: Path | str | None = None,
    limit: int | None = None,
) -> Path:
    backend = _normalized_backend(settings)
    _require_backend_settings(settings, backend)
    started_at = datetime.now(timezone.utc)
    dataset = JsonlDatasetRepository(dataset_path or settings.processed_dataset_path)
    dataset_label = _dataset_label(dataset.dataset_path)
    output_dir = Path(
        run_dir
        or _default_run_dir(
            settings.data_root,
            started_at,
            model_name=settings.model_name,
            dataset_label=dataset_label,
            runs_suite=runs_suite or settings.runs_suite,
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_builder = PromptBuilder()
    sample_metrics: list[dict[str, Any]] = []
    server_latency_records: list[dict[str, Any]] = []
    client_latency_records: list[dict[str, Any]] = []
    parsed_prediction_rows: list[dict[str, Any]] = []
    token_totals = {field: 0 for field in TOKEN_TOTAL_FIELDS}

    _write_json(
        output_dir / "run_config.json",
        _run_config(
            settings,
            backend=backend,
            dataset_path=dataset.dataset_path,
            dataset_label=dataset_label,
            output_dir=output_dir,
            started_at=started_at,
        ),
    )

    with _model_client(settings, backend) as client:
        for index, sample in enumerate(dataset.iter_samples(), start=1):
            if limit is not None and index > limit:
                break

            sample_id = str(sample["sample_id"])
            category = str(sample["category"])
            prompt_category = _prompt_category_for_sample(sample)
            prompt = _apply_model_prompt_mode(prompt_builder.build_prompt(prompt_category), settings)
            image_paths = [Path(path) for path in sample.get("image_paths", [])]

            before_metrics = _metrics_snapshot(settings) if backend == OPENAI_VLLM_BACKEND else {}
            model_response = client.complete(
                prompt=prompt,
                image_paths=image_paths,
                request_id=sample_id,
            )
            if backend == OPENAI_VLLM_BACKEND:
                after_metrics = _metrics_snapshot(settings)
                server_metrics = diff_single_request(before_metrics, after_metrics)
            else:
                server_metrics = _empty_server_metrics()
            server_latency_records.append(server_metrics)
            client_metrics = _client_latency_metrics(model_response.metadata)
            client_latency_records.append(client_metrics)

            parsed = parse_model_response(model_response.raw_text)
            quality = score_prediction(
                prediction=parsed.parsed_json,
                ground_truth=sample["ground_truth"],
            )
            token_counts = _usage_token_counts(model_response.usage)
            for field in TOKEN_TOTAL_FIELDS:
                token_totals[field] += token_counts[field]

            prediction_row = {
                "sample_id": sample_id,
                "pdfClaimId": sample.get("pdfClaimId"),
                "category": category,
                "prompt_category": prompt_category,
                "request_id": model_response.request_id,
                "raw_text": parsed.raw_text,
                "parsed_json": parsed.parsed_json,
                "json_valid": parsed.json_valid,
                "schema_valid": parsed.schema_valid,
                "json_cleanup_applied": parsed.json_cleanup_applied,
                "json_cleanup_reason": parsed.json_cleanup_reason,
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
                    "prompt_category": prompt_category,
                    "json_valid": parsed.json_valid,
                    "schema_valid": parsed.schema_valid,
                    "json_cleanup_applied": parsed.json_cleanup_applied,
                    "json_cleanup_reason": parsed.json_cleanup_reason,
                    "prediction": parsed.parsed_json,
                    "validation_errors": parsed.validation_errors,
                }
            )

            metric_row = {
                "sample_id": sample_id,
                "pdfClaimId": sample.get("pdfClaimId"),
                "category": category,
                "prompt_category": prompt_category,
                "json_valid": parsed.json_valid,
                "schema_valid": parsed.schema_valid,
                "json_cleanup_applied": parsed.json_cleanup_applied,
                "json_cleanup_reason": parsed.json_cleanup_reason,
                **token_counts,
                **quality.to_dict(),
                **server_metrics,
                **client_metrics,
            }
            append_jsonl(output_dir / "sample_metrics.jsonl", metric_row)
            sample_metrics.append(metric_row)

    ended_at = datetime.now(timezone.utc)
    aggregation = aggregate_sample_metrics(sample_metrics)
    pd.DataFrame(aggregation.category_rows).to_csv(output_dir / "category_metrics.csv", index=False)
    pd.DataFrame(
        aggregation.null_field_rows,
        columns=NULL_FIELD_METRIC_COLUMNS,
    ).to_csv(output_dir / "null_field_metrics.csv", index=False)
    _write_json(output_dir / "global_metrics.json", aggregation.global_metrics)
    _write_json(
        output_dir / "parsed_predictions.json",
        {
            "doc_count": len(parsed_prediction_rows),
            "predictions": parsed_prediction_rows,
        },
    )

    latency_summary = _latency_summary(backend, server_latency_records, client_latency_records)
    _write_json(output_dir / "latency_metrics.json", latency_summary)

    if backend == GOOGLE_GENAI_BACKEND:
        cost_metrics = compute_google_genai_cost_metrics(
            GoogleGenAICostInputs(
                total_docs=len(sample_metrics),
                total_input_tokens=token_totals["prompt_tokens"],
                total_visible_output_tokens=token_totals["completion_tokens"],
                total_billable_output_tokens=token_totals["billable_output_tokens"],
                total_thinking_tokens=token_totals["thinking_tokens"],
                input_token_rate_per_1m=settings.google_input_token_rate_per_1m,
                output_token_rate_per_1m=settings.google_output_token_rate_per_1m,
                model_name=settings.model_name,
                thinking_level=settings.google_thinking_level,
                media_resolution=settings.google_media_resolution,
                started_at=started_at,
                ended_at=ended_at,
            )
        )
    else:
        cost_metrics = compute_cost_metrics(
            CostInputs(
                pod_compute_seconds=(ended_at - started_at).total_seconds(),
                pod_rate_per_second=settings.pod_rate_per_second,
                storage_proration_usd=settings.storage_proration_usd,
                total_docs=len(sample_metrics),
                total_output_tokens=token_totals["completion_tokens"],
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


def _normalized_backend(settings: Settings) -> str:
    return settings.inference_backend.strip().lower() or OPENAI_VLLM_BACKEND


def _require_backend_settings(settings: Settings, backend: str) -> None:
    if backend == OPENAI_VLLM_BACKEND:
        settings.require_runpod()
        settings.require_vllm_metrics()
        return
    if backend == GOOGLE_GENAI_BACKEND:
        if settings.google_use_pdf_input:
            raise ValueError(
                "CLAIMBENCH_GOOGLE_USE_PDF_INPUT=true is not implemented in the shared "
                "benchmark path yet. Use false to keep Google GenAI comparable with vLLM "
                "rendered-image inputs."
            )
        settings.require_google_genai()
        return
    raise ValueError(
        "Unsupported CLAIMBENCH_INFERENCE_BACKEND "
        f"{settings.inference_backend!r}. Expected `{OPENAI_VLLM_BACKEND}` or "
        f"`{GOOGLE_GENAI_BACKEND}`."
    )


def _model_client(settings: Settings, backend: str) -> OpenAIVLLMClient | GoogleGenAIClient:
    if backend == GOOGLE_GENAI_BACKEND:
        return GoogleGenAIClient(settings)
    return OpenAIVLLMClient(settings)


def _prompt_category_for_sample(sample: dict[str, Any]) -> str:
    return str(sample.get("prompt_category") or sample["category"])


def _empty_server_metrics() -> dict[str, Any]:
    return {
        "server_e2e_latency_s": None,
        "server_ttft_s": None,
        "server_queue_s": None,
        "server_prefill_s": None,
        "server_decode_s": None,
        "server_time_per_output_token_s": None,
        "server_metrics_ambiguous": False,
    }


def _client_latency_metrics(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "client_e2e_latency_s": metadata.get("client_e2e_latency_s"),
    }


def _latency_summary(
    backend: str,
    server_records: list[dict[str, Any]],
    client_records: list[dict[str, Any]],
) -> dict[str, Any]:
    client_summary = summarize_client_latency(client_records)
    if backend == GOOGLE_GENAI_BACKEND:
        return {
            "latency_mode": "google_generative_ai_client_streaming",
            **client_summary,
        }
    return {
        "latency_mode": "openai_vllm_server_metrics",
        **summarize_server_latency(server_records),
        **client_summary,
    }


def _usage_token_counts(usage: dict[str, Any]) -> dict[str, int]:
    completion_tokens = _int_usage(usage, "completion_tokens")
    billable_output_tokens = _int_usage(usage, "billable_output_tokens") or completion_tokens
    return {
        "prompt_tokens": _int_usage(usage, "prompt_tokens"),
        "completion_tokens": completion_tokens,
        "billable_output_tokens": billable_output_tokens,
        "thinking_tokens": _int_usage(usage, "thoughts_tokens"),
    }


def _int_usage(usage: dict[str, Any], key: str) -> int:
    try:
        return int(usage.get(key) or 0)
    except (TypeError, ValueError):
        return 0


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


def _run_config(
    settings: Settings,
    *,
    backend: str,
    dataset_path: Path,
    dataset_label: str,
    output_dir: Path,
    started_at: datetime,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "model_name": settings.model_name,
        "dataset": dataset_label,
        "dataset_path": str(dataset_path),
        "run_dir": str(output_dir),
        "inference_backend": backend,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "started_at": started_at.isoformat(),
    }
    if backend == OPENAI_VLLM_BACKEND:
        config["use_vllm_json_guardrail"] = settings.use_vllm_json_guardrail
        config["multimodal_content_order"] = settings.multimodal_content_order
        if _qianfan_thinking_active(settings):
            config["qianfan_thinking_mode"] = settings.qianfan_thinking_mode
            config["qianfan_thinking_active"] = True
        if "gemma" in settings.model_name.lower():
            config["gemma_thinking_mode"] = settings.gemma_thinking_mode
    elif backend == GOOGLE_GENAI_BACKEND:
        if settings.google_thinking_level.strip():
            config["google_thinking_level"] = settings.google_thinking_level.strip()
        config["google_media_resolution"] = settings.google_media_resolution
        config["google_use_pdf_input"] = settings.google_use_pdf_input
    return config


def _dataset_label(dataset_path: Path | str) -> str:
    path = Path(dataset_path)
    if path.name == "dataset.jsonl" and path.parent.name:
        return _slugify_run_part(path.parent.name)
    return _slugify_run_part(path.stem or "dataset")


def _default_run_dir(
    data_root: str,
    started_at: datetime,
    *,
    model_name: str,
    dataset_label: str,
    runs_suite: Path | str | None = None,
) -> Path:
    run_id = "_".join(
        (
            _slugify_run_part(model_name),
            _slugify_run_part(dataset_label),
            started_at.strftime("%Y%m%d_%H%M%S"),
        )
    )
    suite_dir = resolve_runs_suite_dir(data_root, runs_suite, default_suite=dataset_label)
    return suite_dir / run_id


def _slugify_run_part(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug or "unknown"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2))
