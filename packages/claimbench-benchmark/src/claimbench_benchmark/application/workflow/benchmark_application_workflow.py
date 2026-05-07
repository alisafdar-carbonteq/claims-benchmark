from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from claimbench_benchmark.application.dto.benchmark_command import (
    BenchmarkRunResult,
    BenchmarkRunSpec,
    RecomputeQualityCommand,
)
from claimbench_benchmark.application.dto.metric_artifact import (
    ParsedPredictionRecord,
    SampleMetricRecord,
)
from claimbench_benchmark.application.services.metric_artifact_mapper_service import (
    TOKEN_TOTAL_FIELDS,
    prediction_observability_fields,
    usage_token_counts,
)
from claimbench_benchmark.application.ports.benchmark_port import (
    BenchmarkDatasetRepositoryFactory,
    BenchmarkRunStore,
    InferenceProviderFactory,
    ProviderLatencyCollector,
    ResponseParser,
    Scorer,
)
from claimbench_benchmark.domain.scoring_aggregates import NULL_FIELD_METRIC_COLUMNS, aggregate_sample_metrics
from claimbench_core.application.ports.core_port import Clock, PromptRepository
from claimbench_core.domain.artifacts import ArtifactRef, EvaluationRunManifest
from claimbench_core.domain.run_suites import resolve_runs_suite_dir


class RunBenchmarkWorkflow:
    def __init__(
        self,
        *,
        dataset_repository_factory: BenchmarkDatasetRepositoryFactory,
        provider_factory: InferenceProviderFactory,
        prompt_repository: PromptRepository,
        response_parser: ResponseParser,
        scorer: Scorer,
        run_store: BenchmarkRunStore,
        clock: Clock,
    ) -> None:
        self.dataset_repository_factory = dataset_repository_factory
        self.provider_factory = provider_factory
        self.prompt_repository = prompt_repository
        self.response_parser = response_parser
        self.scorer = scorer
        self.run_store = run_store
        self.clock = clock

    def run(self, spec: BenchmarkRunSpec) -> BenchmarkRunResult:
        provider_bundle = self.provider_factory.create(spec.settings)
        backend = provider_bundle.provider.name
        latency_collector = provider_bundle.latency_collector
        started_at = self.clock.now()
        dataset = self.dataset_repository_factory.create(
            spec.dataset_path or spec.settings.processed_dataset_path
        )
        dataset_label = _dataset_label(dataset.dataset_path)
        output_dir = Path(
            spec.run_dir
            or _default_run_dir(
                spec.settings.data_root,
                started_at,
                model_name=spec.settings.model_name,
                dataset_label=dataset_label,
                runs_suite=spec.runs_suite or spec.settings.runs_suite,
            )
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        self.run_store.write_json(
            output_dir / "run_config.json",
            _run_config(
                spec.settings,
                backend=backend,
                dataset_path=dataset.dataset_path,
                dataset_label=dataset_label,
                output_dir=output_dir,
                started_at=started_at,
            ),
        )

        sample_metrics: list[dict[str, Any]] = []
        server_latency_records: list[dict[str, Any]] = []
        client_latency_records: list[dict[str, Any]] = []
        parsed_prediction_rows: list[dict[str, Any]] = []
        token_totals = {field: 0 for field in TOKEN_TOTAL_FIELDS}

        with provider_bundle.create_client() as client:
            for index, sample in enumerate(dataset.iter_samples(), start=1):
                if spec.limit is not None and index > spec.limit:
                    break
                sample_id = str(sample["sample_id"])
                category = str(sample["category"])
                prompt_category = _prompt_category_for_sample(sample)
                prompt = _apply_model_prompt_mode(
                    self.prompt_repository.load_prompt(prompt_category),
                    spec.settings,
                )
                image_paths = [Path(path) for path in sample.get("image_paths", [])]
                before_metrics = latency_collector.before_request()
                model_response = client.complete(
                    prompt=prompt,
                    image_paths=image_paths,
                    request_id=sample_id,
                )
                server_metrics, client_metrics = latency_collector.after_request(
                    before_metrics,
                    model_response,
                )
                server_latency_records.append(server_metrics)
                client_latency_records.append(client_metrics)
                parsed = self.response_parser.parse(model_response.raw_text)
                quality = self.scorer.score(
                    prediction=parsed.parsed_json,
                    ground_truth=sample["ground_truth"],
                )
                token_counts = usage_token_counts(model_response.usage)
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
                self.run_store.append_jsonl(output_dir / "predictions.jsonl", prediction_row)

                parsed_prediction_rows.append(
                    ParsedPredictionRecord(
                        sample_id=sample_id,
                        pdf_claim_id=sample.get("pdfClaimId"),
                        category=category,
                        prompt_category=prompt_category,
                        json_valid=parsed.json_valid,
                        schema_valid=parsed.schema_valid,
                        json_cleanup_applied=parsed.json_cleanup_applied,
                        json_cleanup_reason=parsed.json_cleanup_reason,
                        prediction=parsed.parsed_json,
                        validation_errors=parsed.validation_errors,
                    ).to_dict()
                )
                metric_row = SampleMetricRecord(
                    base_fields={
                        "sample_id": sample_id,
                        "pdfClaimId": sample.get("pdfClaimId"),
                        "category": category,
                        "prompt_category": prompt_category,
                        "json_valid": parsed.json_valid,
                        "schema_valid": parsed.schema_valid,
                        "json_cleanup_applied": parsed.json_cleanup_applied,
                        "json_cleanup_reason": parsed.json_cleanup_reason,
                    },
                    observability_fields={
                        **token_counts,
                        **server_metrics,
                        **client_metrics,
                    },
                    quality_fields=quality.to_dict(),
                ).to_dict()
                self.run_store.append_jsonl(output_dir / "sample_metrics.jsonl", metric_row)
                sample_metrics.append(metric_row)

        ended_at = self.clock.now()
        self._write_metric_artifacts(
            output_dir=output_dir,
            sample_metrics=sample_metrics,
            parsed_prediction_rows=parsed_prediction_rows,
            latency_collector=latency_collector,
            server_latency_records=server_latency_records,
            client_latency_records=client_latency_records,
        )
        self.run_store.write_json(
            output_dir / "evaluation_run_manifest.json",
            EvaluationRunManifest(
                run_id=output_dir.name,
                run_name=output_dir.name,
                created_at=started_at,
                completed_at=ended_at,
                dataset_manifest=None,
                model_target=spec.settings.model_name,
                provider=backend,
                artifacts=[
                    ArtifactRef(uri="predictions.jsonl", media_type="application/jsonl"),
                    ArtifactRef(uri="sample_metrics.jsonl", media_type="application/jsonl"),
                    ArtifactRef(uri="global_metrics.json", media_type="application/json"),
                    ArtifactRef(uri="latency_metrics.json", media_type="application/json"),
                ],
                metrics_artifact=ArtifactRef(uri="global_metrics.json", media_type="application/json"),
                predictions_artifact=ArtifactRef(uri="predictions.jsonl", media_type="application/jsonl"),
                latency_artifact=ArtifactRef(uri="latency_metrics.json", media_type="application/json"),
            ).model_dump(mode="json"),
        )
        return BenchmarkRunResult(output_dir=output_dir)

    def _write_metric_artifacts(
        self,
        *,
        output_dir: Path,
        sample_metrics: list[dict[str, Any]],
        parsed_prediction_rows: list[dict[str, Any]],
        latency_collector: ProviderLatencyCollector,
        server_latency_records: list[dict[str, Any]],
        client_latency_records: list[dict[str, Any]],
    ) -> None:
        aggregation = aggregate_sample_metrics(sample_metrics)
        self.run_store.write_category_metrics(output_dir / "category_metrics.csv", aggregation.category_rows)
        self.run_store.write_null_field_metrics(
            output_dir / "null_field_metrics.csv",
            aggregation.null_field_rows,
            columns=NULL_FIELD_METRIC_COLUMNS,
        )
        self.run_store.write_json(output_dir / "global_metrics.json", aggregation.global_metrics)
        self.run_store.write_json(
            output_dir / "parsed_predictions.json",
            {
                "doc_count": len(parsed_prediction_rows),
                "predictions": parsed_prediction_rows,
            },
        )
        self.run_store.write_json(
            output_dir / "latency_metrics.json",
            latency_collector.summarize(server_latency_records, client_latency_records),
        )


class RecomputeQualityWorkflow:
    def __init__(
        self,
        *,
        response_parser: ResponseParser,
        scorer: Scorer,
        run_store: BenchmarkRunStore,
    ) -> None:
        self.response_parser = response_parser
        self.scorer = scorer
        self.run_store = run_store

    def run(self, command: RecomputeQualityCommand) -> Path:
        samples = {row["sample_id"]: row for row in self.run_store.read_jsonl(command.dataset_path)}
        sample_metrics: list[dict[str, Any]] = []
        parsed_prediction_rows: list[dict[str, Any]] = []
        for prediction in self.run_store.read_jsonl(command.predictions_path):
            sample_id = prediction["sample_id"]
            sample = samples[sample_id]
            parsed_json = prediction.get("parsed_json")
            json_valid = bool(prediction.get("json_valid"))
            schema_valid = bool(prediction.get("schema_valid"))
            json_cleanup_applied = bool(prediction.get("json_cleanup_applied"))
            json_cleanup_reason = prediction.get("json_cleanup_reason")
            validation_errors = prediction.get("validation_errors") or []
            if parsed_json is None and prediction.get("raw_text"):
                parsed = self.response_parser.parse(str(prediction["raw_text"]))
                parsed_json = parsed.parsed_json
                json_valid = parsed.json_valid
                schema_valid = parsed.schema_valid
                json_cleanup_applied = parsed.json_cleanup_applied
                json_cleanup_reason = parsed.json_cleanup_reason
                validation_errors = parsed.validation_errors
            prompt_category = prediction.get(
                "prompt_category",
                sample.get("prompt_category", sample.get("category")),
            )
            quality = self.scorer.score(
                prediction=parsed_json,
                ground_truth=sample["ground_truth"],
            )
            parsed_prediction_rows.append(
                ParsedPredictionRecord(
                    sample_id=sample_id,
                    pdf_claim_id=sample.get("pdfClaimId"),
                    category=sample.get("category"),
                    prompt_category=prompt_category,
                    json_valid=json_valid,
                    schema_valid=schema_valid,
                    json_cleanup_applied=json_cleanup_applied,
                    json_cleanup_reason=json_cleanup_reason,
                    prediction=parsed_json,
                    validation_errors=validation_errors,
                ).to_dict()
            )
            sample_metrics.append(
                SampleMetricRecord(
                    base_fields={
                        "sample_id": sample_id,
                        "pdfClaimId": sample.get("pdfClaimId"),
                        "category": sample.get("category"),
                        "prompt_category": prompt_category,
                        "json_valid": json_valid,
                        "schema_valid": schema_valid,
                        "json_cleanup_applied": json_cleanup_applied,
                        "json_cleanup_reason": json_cleanup_reason,
                    },
                    observability_fields=prediction_observability_fields(prediction),
                    quality_fields=quality.to_dict(),
                ).to_dict()
            )

        command.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_store.write_jsonl(command.output_dir / "sample_metrics.jsonl", sample_metrics)
        aggregation = aggregate_sample_metrics(sample_metrics)
        self.run_store.write_category_metrics(command.output_dir / "category_metrics.csv", aggregation.category_rows)
        self.run_store.write_null_field_metrics(
            command.output_dir / "null_field_metrics.csv",
            aggregation.null_field_rows,
            columns=NULL_FIELD_METRIC_COLUMNS,
        )
        self.run_store.write_json(command.output_dir / "global_metrics.json", aggregation.global_metrics)
        self.run_store.write_json(
            command.output_dir / "parsed_predictions.json",
            {
                "doc_count": len(parsed_prediction_rows),
                "predictions": parsed_prediction_rows,
            },
        )
        return command.output_dir


class BenchmarkApplication:
    def __init__(
        self,
        *,
        run_benchmark_workflow: RunBenchmarkWorkflow,
        recompute_quality_workflow: RecomputeQualityWorkflow,
    ) -> None:
        self.run_benchmark_workflow = run_benchmark_workflow
        self.recompute_quality_workflow = recompute_quality_workflow

    def run(
        self,
        settings: Any,
        *,
        dataset_path: Path | str | None = None,
        run_dir: Path | str | None = None,
        runs_suite: Path | str | None = None,
        limit: int | None = None,
    ) -> Path:
        return self.run_benchmark_workflow.run(
            BenchmarkRunSpec(
                settings=settings,
                dataset_path=dataset_path,
                run_dir=run_dir,
                runs_suite=runs_suite,
                limit=limit,
            )
        ).output_dir

    def recompute_quality(
        self,
        *,
        dataset_path: Path | str,
        predictions_path: Path | str,
        output_dir: Path | str,
    ) -> Path:
        return self.recompute_quality_workflow.run(
            RecomputeQualityCommand(
                dataset_path=Path(dataset_path),
                predictions_path=Path(predictions_path),
                output_dir=Path(output_dir),
            )
        )


def _prompt_category_for_sample(sample: dict[str, Any]) -> str:
    return str(sample.get("prompt_category") or sample["category"])


def _require_backend_settings(settings: Any, backend: str) -> None:
    provider_settings = settings.model_copy(update={"inference_backend": backend})
    if backend == "google_genai":
        provider_settings.require_google_genai()
    elif backend == "openai_vllm":
        provider_settings.require_runpod()
        provider_settings.require_vllm_metrics()


def _latency_summary(
    backend: str,
    server_records: list[dict[str, Any]],
    client_records: list[dict[str, Any]],
) -> dict[str, Any]:
    client_summary = {
        "client_e2e_latency_s": _summarize_values(
            [
                float(record["client_e2e_latency_s"])
                for record in client_records
                if record.get("client_e2e_latency_s") is not None
            ]
        )
    }
    if backend == "google_genai":
        return {
            "latency_mode": "google_generative_ai_client_streaming",
            **client_summary,
        }
    server_summary = {
        field: _summarize_values(
            [
                float(record[field])
                for record in server_records
                if record.get(field) is not None and not record.get("server_metrics_ambiguous", False)
            ]
        )
        for field in (
            "server_e2e_latency_s",
            "server_ttft_s",
            "server_queue_s",
            "server_prefill_s",
            "server_decode_s",
            "server_time_per_output_token_s",
        )
    }
    return {
        "latency_mode": "openai_vllm_server_metrics",
        **server_summary,
        **client_summary,
    }


def _summarize_values(values: list[float]) -> dict[str, float | int | None]:
    from statistics import mean

    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None}
    return {
        "count": len(values),
        "mean": mean(values),
        "p50": _quantile(values, 0.50),
        "p90": _quantile(values, 0.90),
        "p95": _quantile(values, 0.95),
    }


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _apply_model_prompt_mode(prompt: str, settings: Any) -> str:
    if _qianfan_thinking_active(settings):
        return f"{prompt.rstrip()}<think>"
    return prompt


def _qianfan_thinking_active(settings: Any) -> bool:
    return settings.qianfan_thinking_mode and "qianfan-ocr" in settings.model_name.lower()


def _run_config(
    settings: Any,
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
    if backend == "openai_vllm":
        config["use_vllm_json_guardrail"] = settings.use_vllm_json_guardrail
        config["multimodal_content_order"] = settings.multimodal_content_order
        if _qianfan_thinking_active(settings):
            config["qianfan_thinking_mode"] = settings.qianfan_thinking_mode
            config["qianfan_thinking_active"] = True
        if "gemma" in settings.model_name.lower():
            config["gemma_thinking_mode"] = settings.gemma_thinking_mode
    elif backend == "google_genai":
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
    import re

    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug or "unknown"
