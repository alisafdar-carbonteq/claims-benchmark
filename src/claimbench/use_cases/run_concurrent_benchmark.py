from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any

import pandas as pd

from claimbench.adapters.dataset.jsonl_repository import JsonlDatasetRepository
from claimbench.adapters.inference.openai_vllm_client import OpenAIVLLMClient
from claimbench.adapters.inference.prompt_builder import PromptBuilder
from claimbench.adapters.inference.response_parser import ParsedResponse, parse_model_response
from claimbench.adapters.inference.types import ModelClientResponse
from claimbench.adapters.observability.cost import CostInputs, compute_cost_metrics
from claimbench.adapters.observability.vllm_metrics import (
    fetch_metrics_text,
    flatten_pressure_snapshot,
    parse_pressure_snapshot,
    summarize_client_latency,
    summarize_pressure_batch,
    summarize_pressure_run,
    summarize_server_latency,
)
from claimbench.adapters.scoring.aggregates import NULL_FIELD_METRIC_COLUMNS, aggregate_sample_metrics
from claimbench.adapters.scoring.quality import QualityMetrics, score_prediction
from claimbench.config.run_suites import resolve_runs_suite_dir
from claimbench.config.settings import Settings
from claimbench.use_cases.generate_plots import generate_plots
from claimbench.use_cases.run_benchmark import (
    OPENAI_VLLM_BACKEND,
    TOKEN_TOTAL_FIELDS,
    _apply_model_prompt_mode,
    _client_latency_metrics,
    _dataset_label,
    _empty_server_metrics,
    _normalized_backend,
    _prompt_category_for_sample,
    _require_backend_settings,
    _run_config,
    _slugify_run_part,
    _usage_token_counts,
    _write_json,
)
from claimbench.utils.jsonl import append_jsonl


@dataclass(frozen=True)
class SampleWorkItem:
    index: int
    sample: dict[str, Any]
    sample_id: str
    category: str
    prompt_category: str
    prompt: str
    image_paths: list[Path]


@dataclass(frozen=True)
class SampleRunResult:
    item: SampleWorkItem
    model_response: ModelClientResponse
    parsed: ParsedResponse
    quality: QualityMetrics
    token_counts: dict[str, int]
    client_metrics: dict[str, Any]


def run_concurrent_benchmark(
    settings: Settings,
    *,
    dataset_path: Path | str | None = None,
    run_dir: Path | str | None = None,
    runs_suite: Path | str | None = None,
    limit: int | None = None,
    concurrency: int | None = None,
) -> Path:
    backend = _normalized_backend(settings)
    _require_backend_settings(settings, backend)
    if backend != OPENAI_VLLM_BACKEND:
        raise ValueError("The concurrent benchmark currently supports only openai_vllm.")

    concurrency_value = concurrency or settings.benchmark_concurrency
    if concurrency_value < 1:
        raise ValueError("Benchmark concurrency must be >= 1.")

    started_at = datetime.now(timezone.utc)
    dataset = JsonlDatasetRepository(dataset_path or settings.processed_dataset_path)
    dataset_label = _dataset_label(dataset.dataset_path)
    output_dir = Path(
        run_dir
        or _default_concurrent_run_dir(
            settings.data_root,
            started_at,
            model_name=settings.model_name,
            dataset_label=dataset_label,
            runs_suite=runs_suite or settings.runs_suite,
            concurrency=concurrency_value,
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        output_dir / "run_config.json",
        _concurrent_run_config(
            settings,
            dataset_path=dataset.dataset_path,
            dataset_label=dataset_label,
            output_dir=output_dir,
            started_at=started_at,
            concurrency=concurrency_value,
        ),
    )

    work_items = _work_items(
        settings,
        dataset=dataset,
        limit=limit,
    )
    sample_metrics: list[dict[str, Any]] = []
    server_latency_records: list[dict[str, Any]] = []
    client_latency_records: list[dict[str, Any]] = []
    parsed_prediction_rows: list[dict[str, Any]] = []
    batch_metric_rows: list[dict[str, Any]] = []
    token_totals = {field: 0 for field in TOKEN_TOTAL_FIELDS}

    with ThreadPoolExecutor(max_workers=concurrency_value) as executor:
        for batch_id, batch in enumerate(_chunks(work_items, concurrency_value), start=1):
            before_snapshot = _fetch_pressure_snapshot(settings)
            sampled_snapshots: list[dict[str, Any]] = []
            stop_sampling = threading.Event()
            batch_started_at = datetime.now(timezone.utc)
            batch_started_perf = time.perf_counter()
            sampler = threading.Thread(
                target=_sample_metrics_until_stopped,
                kwargs={
                    "settings": settings,
                    "batch_id": batch_id,
                    "output_dir": output_dir,
                    "stop_sampling": stop_sampling,
                    "sampled_snapshots": sampled_snapshots,
                },
                daemon=True,
            )
            sampler.start()
            try:
                futures = {
                    executor.submit(_run_sample, settings, item): item
                    for item in batch
                }
                results = [future.result() for future in as_completed(futures)]
            finally:
                stop_sampling.set()
                sampler.join(timeout=settings.vllm_metrics_sample_interval_seconds + 5.0)

            after_snapshot = _fetch_pressure_snapshot(settings)
            batch_ended_at = datetime.now(timezone.utc)
            batch_pressure = summarize_pressure_batch(
                before=before_snapshot,
                after=after_snapshot,
                samples=sampled_snapshots,
            )
            batch_row = {
                "batch_id": batch_id,
                "batch_size": len(batch),
                "benchmark_concurrency": concurrency_value,
                "sample_ids": [item.sample_id for item in batch],
                "started_at": batch_started_at.isoformat(),
                "ended_at": batch_ended_at.isoformat(),
                "duration_seconds": time.perf_counter() - batch_started_perf,
                **batch_pressure,
            }
            append_jsonl(output_dir / "vllm_batch_metrics.jsonl", batch_row)
            batch_metric_rows.append(batch_row)

            for result in sorted(results, key=lambda value: value.item.index):
                server_metrics = _batch_scoped_server_metrics(
                    batch_id=batch_id,
                    batch_size=len(batch),
                    concurrency=concurrency_value,
                    batch_pressure=batch_pressure,
                )
                _append_result_artifacts(
                    output_dir=output_dir,
                    result=result,
                    server_metrics=server_metrics,
                    sample_metrics=sample_metrics,
                    server_latency_records=server_latency_records,
                    client_latency_records=client_latency_records,
                    parsed_prediction_rows=parsed_prediction_rows,
                    token_totals=token_totals,
                )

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

    pressure_summary = summarize_pressure_run(
        batch_metric_rows,
        sample_count=len(sample_metrics),
        concurrency=concurrency_value,
    )
    _write_json(output_dir / "vllm_pressure_summary.json", pressure_summary)
    _write_json(
        output_dir / "latency_metrics.json",
        {
            "latency_mode": "openai_vllm_concurrency_client_latency_batch_pressure",
            "benchmark_concurrency": concurrency_value,
            "server_metrics_scope": "concurrency_batch",
            "server_metrics_ambiguous_count": len(server_latency_records),
            **summarize_server_latency(server_latency_records),
            **summarize_client_latency(client_latency_records),
            "vllm_pressure_summary": pressure_summary,
        },
    )
    _write_json(
        output_dir / "cost_metrics.json",
        compute_cost_metrics(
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
        ),
    )
    generate_plots(output_dir)
    return output_dir


def _work_items(
    settings: Settings,
    *,
    dataset: JsonlDatasetRepository,
    limit: int | None,
) -> list[SampleWorkItem]:
    prompt_builder = PromptBuilder()
    items: list[SampleWorkItem] = []
    for index, sample in enumerate(dataset.iter_samples(), start=1):
        if limit is not None and index > limit:
            break
        prompt_category = _prompt_category_for_sample(sample)
        items.append(
            SampleWorkItem(
                index=index,
                sample=sample,
                sample_id=str(sample["sample_id"]),
                category=str(sample["category"]),
                prompt_category=prompt_category,
                prompt=_apply_model_prompt_mode(
                    prompt_builder.build_prompt(prompt_category),
                    settings,
                ),
                image_paths=[Path(path) for path in sample.get("image_paths", [])],
            )
        )
    return items


def _run_sample(settings: Settings, item: SampleWorkItem) -> SampleRunResult:
    with OpenAIVLLMClient(settings) as client:
        model_response = client.complete(
            prompt=item.prompt,
            image_paths=item.image_paths,
            request_id=item.sample_id,
        )
    parsed = parse_model_response(model_response.raw_text)
    quality = score_prediction(
        prediction=parsed.parsed_json,
        ground_truth=item.sample["ground_truth"],
    )
    token_counts = _usage_token_counts(model_response.usage)
    return SampleRunResult(
        item=item,
        model_response=model_response,
        parsed=parsed,
        quality=quality,
        token_counts=token_counts,
        client_metrics=_client_latency_metrics(model_response.metadata),
    )


def _append_result_artifacts(
    *,
    output_dir: Path,
    result: SampleRunResult,
    server_metrics: dict[str, Any],
    sample_metrics: list[dict[str, Any]],
    server_latency_records: list[dict[str, Any]],
    client_latency_records: list[dict[str, Any]],
    parsed_prediction_rows: list[dict[str, Any]],
    token_totals: dict[str, int],
) -> None:
    item = result.item
    for field in TOKEN_TOTAL_FIELDS:
        token_totals[field] += result.token_counts[field]

    prediction_row = {
        "sample_id": item.sample_id,
        "pdfClaimId": item.sample.get("pdfClaimId"),
        "category": item.category,
        "prompt_category": item.prompt_category,
        "request_id": result.model_response.request_id,
        "raw_text": result.parsed.raw_text,
        "parsed_json": result.parsed.parsed_json,
        "json_valid": result.parsed.json_valid,
        "schema_valid": result.parsed.schema_valid,
        "json_cleanup_applied": result.parsed.json_cleanup_applied,
        "json_cleanup_reason": result.parsed.json_cleanup_reason,
        "validation_errors": result.parsed.validation_errors,
        "usage": result.model_response.usage,
        "metadata": result.model_response.metadata,
        "server_metrics": server_metrics,
    }
    append_jsonl(output_dir / "predictions.jsonl", prediction_row)

    parsed_prediction_rows.append(
        {
            "sample_id": item.sample_id,
            "pdfClaimId": item.sample.get("pdfClaimId"),
            "category": item.category,
            "prompt_category": item.prompt_category,
            "json_valid": result.parsed.json_valid,
            "schema_valid": result.parsed.schema_valid,
            "json_cleanup_applied": result.parsed.json_cleanup_applied,
            "json_cleanup_reason": result.parsed.json_cleanup_reason,
            "prediction": result.parsed.parsed_json,
            "validation_errors": result.parsed.validation_errors,
        }
    )

    metric_row = {
        "sample_id": item.sample_id,
        "pdfClaimId": item.sample.get("pdfClaimId"),
        "category": item.category,
        "prompt_category": item.prompt_category,
        "json_valid": result.parsed.json_valid,
        "schema_valid": result.parsed.schema_valid,
        "json_cleanup_applied": result.parsed.json_cleanup_applied,
        "json_cleanup_reason": result.parsed.json_cleanup_reason,
        **result.token_counts,
        **result.quality.to_dict(),
        **server_metrics,
        **result.client_metrics,
    }
    append_jsonl(output_dir / "sample_metrics.jsonl", metric_row)
    sample_metrics.append(metric_row)
    server_latency_records.append(server_metrics)
    client_latency_records.append(result.client_metrics)


def _batch_scoped_server_metrics(
    *,
    batch_id: int,
    batch_size: int,
    concurrency: int,
    batch_pressure: dict[str, Any],
) -> dict[str, Any]:
    return {
        **_empty_server_metrics(),
        "server_metrics_ambiguous": True,
        "server_metrics_scope": "concurrency_batch",
        "vllm_batch_id": batch_id,
        "vllm_batch_size": batch_size,
        "benchmark_concurrency": concurrency,
        **batch_pressure,
    }


def _sample_metrics_until_stopped(
    *,
    settings: Settings,
    batch_id: int,
    output_dir: Path,
    stop_sampling: threading.Event,
    sampled_snapshots: list[dict[str, Any]],
) -> None:
    while not stop_sampling.is_set():
        timestamp = time.time()
        try:
            snapshot = _fetch_pressure_snapshot(settings)
            sampled_snapshots.append(snapshot)
            row = {
                "batch_id": batch_id,
                "ts": timestamp,
                "ok": True,
                **flatten_pressure_snapshot(snapshot),
            }
        except Exception as exc:  # noqa: BLE001 - metrics sampling should not kill requests.
            row = {
                "batch_id": batch_id,
                "ts": timestamp,
                "ok": False,
                "error": repr(exc),
            }
        append_jsonl(output_dir / "vllm_metrics_timeseries.jsonl", row)
        stop_sampling.wait(settings.vllm_metrics_sample_interval_seconds)


def _fetch_pressure_snapshot(settings: Settings) -> dict[str, Any]:
    text = fetch_metrics_text(
        settings.vllm_metrics_url,
        timeout_seconds=min(settings.request_timeout_seconds, 10.0),
    )
    return parse_pressure_snapshot(text)


def _chunks(items: list[SampleWorkItem], size: int) -> list[list[SampleWorkItem]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _concurrent_run_config(
    settings: Settings,
    *,
    dataset_path: Path,
    dataset_label: str,
    output_dir: Path,
    started_at: datetime,
    concurrency: int,
) -> dict[str, Any]:
    config = _run_config(
        settings,
        backend=OPENAI_VLLM_BACKEND,
        dataset_path=dataset_path,
        dataset_label=dataset_label,
        output_dir=output_dir,
        started_at=started_at,
    )
    config.update(
        {
            "benchmark_mode": "concurrency",
            "benchmark_concurrency": concurrency,
            "vllm_metrics_url": settings.vllm_metrics_url,
            "vllm_metrics_sample_interval_seconds": (
                settings.vllm_metrics_sample_interval_seconds
            ),
        }
    )
    return config


def _default_concurrent_run_dir(
    data_root: str,
    started_at: datetime,
    *,
    model_name: str,
    dataset_label: str,
    runs_suite: Path | str | None,
    concurrency: int,
) -> Path:
    run_id = "_".join(
        (
            _slugify_run_part(f"{model_name}-conc{concurrency}"),
            _slugify_run_part(dataset_label),
            started_at.strftime("%Y%m%d_%H%M%S"),
        )
    )
    suite_dir = resolve_runs_suite_dir(data_root, runs_suite, default_suite=dataset_label)
    return suite_dir / run_id
