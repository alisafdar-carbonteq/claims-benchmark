from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from claimbench.adapters.inference.types import ModelClientResponse
from claimbench.config.settings import Settings
from claimbench.use_cases import run_concurrent_benchmark as concurrent_module
from claimbench.use_cases.run_concurrent_benchmark import run_concurrent_benchmark
from claimbench.utils.jsonl import read_jsonl, write_jsonl


CLAIM_JSON = {
    "vendor": "Vendor",
    "facility": None,
    "invoiceNumber": None,
    "taxId": None,
    "patients": [
        {
            "firstName": "Jane",
            "lastName": "Doe",
            "middleName": None,
            "hospitalAdmitDate": None,
            "hospitalReleaseDate": None,
            "dob": None,
            "physician": None,
            "gender": "U",
            "services": [
                {
                    "dos": "2026-01-01",
                    "cptCode": "99213",
                    "modifiers": None,
                    "charge": 100,
                }
            ],
        }
    ],
}


class FakeOpenAIVLLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def __enter__(self) -> FakeOpenAIVLLMClient:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def complete(
        self,
        *,
        prompt: str,
        image_paths: list[Path],
        request_id: str | None = None,
    ) -> ModelClientResponse:
        return ModelClientResponse(
            request_id=request_id or "request",
            raw_text=json.dumps(CLAIM_JSON),
            response_json={
                "id": request_id,
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(CLAIM_JSON),
                        }
                    }
                ],
            },
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
            },
            metadata={
                "client_e2e_latency_s": 0.1,
                "prompt": prompt,
                "image_count": len(image_paths),
            },
        )


def test_run_concurrent_benchmark_writes_batch_pressure_artifacts(
    tmp_path,
    monkeypatch,
) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    write_jsonl(dataset_path, [_sample_row(index) for index in range(70)])
    run_dir = tmp_path / "run"
    metric_call_count = {"value": 0}

    def fake_fetch_metrics_text(
        metrics_url: str,
        *,
        timeout_seconds: float = 10.0,
    ) -> str:
        del metrics_url, timeout_seconds
        metric_call_count["value"] += 1
        index = metric_call_count["value"]
        running = 3 if index % 3 == 2 else 0
        waiting = 1 if index % 5 == 0 else 0
        return f"""
        vllm:num_requests_running {running}
        vllm:num_requests_waiting {waiting}
        vllm:num_requests_waiting_by_reason{{reason="waiting_for_kv"}} {waiting}
        vllm:kv_cache_usage_perc {0.40 + (index * 0.01)}
        vllm:num_preemptions_total 0
        vllm:prompt_tokens_total {index * 10}
        vllm:generation_tokens_total {index * 5}
        vllm:prefix_cache_queries {index * 3}
        vllm:prefix_cache_hits {index}
        vllm:spec_decode_num_accepted_tokens_total {index * 2}
        vllm:spec_decode_num_draft_tokens_total {index * 4}
        vllm:spec_decode_num_drafts_total {index}
        vllm:e2e_request_latency_seconds_count {index}
        vllm:e2e_request_latency_seconds_sum {index * 2}
        """

    def fake_generate_plots(output_dir: Path) -> None:
        (output_dir / "plots").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(concurrent_module, "OpenAIVLLMClient", FakeOpenAIVLLMClient)
    monkeypatch.setattr(concurrent_module, "fetch_metrics_text", fake_fetch_metrics_text)
    monkeypatch.setattr(concurrent_module, "generate_plots", fake_generate_plots)

    settings = Settings(
        _env_file=None,
        runpod_base_url="http://example.test/v1",
        runpod_api_key="test-key",
        vllm_metrics_url="http://example.test/metrics",
        model_name="gemma-r32-l40s-fp8-mtp1",
        data_root=str(tmp_path),
        request_timeout_seconds=30,
        vllm_metrics_sample_interval_seconds=0.001,
    )

    output_dir = run_concurrent_benchmark(
        settings,
        dataset_path=dataset_path,
        run_dir=run_dir,
        concurrency=3,
    )

    assert output_dir == run_dir
    for artifact in (
        "run_config.json",
        "predictions.jsonl",
        "sample_metrics.jsonl",
        "vllm_batch_metrics.jsonl",
        "vllm_metrics_timeseries.jsonl",
        "vllm_pressure_summary.json",
        "latency_metrics.json",
        "global_metrics.json",
        "category_metrics.csv",
        "null_field_metrics.csv",
        "cost_metrics.json",
        "parsed_predictions.json",
    ):
        assert (run_dir / artifact).exists()
    assert (run_dir / "plots").exists()

    run_config = json.loads((run_dir / "run_config.json").read_text())
    assert run_config["benchmark_mode"] == "concurrency"
    assert run_config["benchmark_concurrency"] == 3
    assert run_config["vllm_metrics_sample_interval_seconds"] == 0.001

    sample_metrics = list(read_jsonl(run_dir / "sample_metrics.jsonl"))
    assert len(sample_metrics) == 70
    assert {row["vllm_batch_id"] for row in sample_metrics} == set(range(1, 25))
    assert all(row["server_metrics_scope"] == "concurrency_batch" for row in sample_metrics)
    assert all(row["server_metrics_ambiguous"] is True for row in sample_metrics)
    assert all(row["server_e2e_latency_s"] is None for row in sample_metrics)
    assert all(row["client_e2e_latency_s"] == 0.1 for row in sample_metrics)
    assert all("vllm_max_num_requests_running" in row for row in sample_metrics)

    batch_metrics = list(read_jsonl(run_dir / "vllm_batch_metrics.jsonl"))
    assert len(batch_metrics) == 24
    assert batch_metrics[0]["batch_size"] == 3
    assert batch_metrics[-1]["batch_size"] == 1

    timeseries = list(read_jsonl(run_dir / "vllm_metrics_timeseries.jsonl"))
    assert timeseries
    assert {row["batch_id"] for row in timeseries} == set(range(1, 25))

    pressure_summary = json.loads((run_dir / "vllm_pressure_summary.json").read_text())
    assert pressure_summary["batch_count"] == 24
    assert pressure_summary["sample_count"] == 70
    assert pressure_summary["benchmark_concurrency"] == 3

    latency_metrics = json.loads((run_dir / "latency_metrics.json").read_text())
    assert latency_metrics["latency_mode"] == (
        "openai_vllm_concurrency_client_latency_batch_pressure"
    )
    assert latency_metrics["server_metrics_scope"] == "concurrency_batch"
    assert latency_metrics["server_e2e_latency_s"]["count"] == 0
    assert latency_metrics["client_e2e_latency_s"]["count"] == 70


def _sample_row(index: int) -> dict[str, Any]:
    return {
        "sample_id": f"cms-1500_doc-{index}",
        "pdfClaimId": f"doc-{index}",
        "category": "cms-1500",
        "prompt_category": "cms-1500",
        "image_paths": [],
        "ground_truth": CLAIM_JSON,
        "schema_name": "claim",
        "metadata": {
            "page_count": 1,
        },
    }
