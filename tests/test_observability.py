from __future__ import annotations

from datetime import datetime, timezone

from claimbench.adapters.observability.cost import (
    CostInputs,
    GeminiCostInputs,
    compute_cost_metrics,
    compute_gemini_cost_metrics,
)
from claimbench.adapters.observability.vllm_metrics import (
    diff_single_request,
    parse_metric_snapshot,
    summarize_client_latency,
)


def test_vllm_metric_diff_single_request() -> None:
    before = parse_metric_snapshot(
        """
        vllm:e2e_request_latency_seconds_sum{model_name="m"} 10
        vllm:e2e_request_latency_seconds_count{model_name="m"} 5
        vllm:time_to_first_token_seconds_sum{model_name="m"} 2
        vllm:time_to_first_token_seconds_count{model_name="m"} 5
        """
    )
    after = parse_metric_snapshot(
        """
        vllm:e2e_request_latency_seconds_sum{model_name="m"} 11.25
        vllm:e2e_request_latency_seconds_count{model_name="m"} 6
        vllm:time_to_first_token_seconds_sum{model_name="m"} 2.40
        vllm:time_to_first_token_seconds_count{model_name="m"} 6
        """
    )

    diff = diff_single_request(before, after)

    assert diff["server_e2e_latency_s"] == 1.25
    assert round(diff["server_ttft_s"], 2) == 0.40
    assert diff["server_metrics_ambiguous"] is False


def test_vllm_metric_diff_marks_ambiguous_when_count_jumps() -> None:
    before = parse_metric_snapshot("vllm:e2e_request_latency_seconds_sum 10\nvllm:e2e_request_latency_seconds_count 5")
    after = parse_metric_snapshot("vllm:e2e_request_latency_seconds_sum 13\nvllm:e2e_request_latency_seconds_count 7")

    diff = diff_single_request(before, after)

    assert diff["server_e2e_latency_s"] is None
    assert diff["server_metrics_ambiguous"] is True


def test_cost_formulas() -> None:
    metrics = compute_cost_metrics(
        CostInputs(
            pod_compute_seconds=100,
            pod_rate_per_second=0.01,
            storage_proration_usd=0.25,
            total_docs=5,
            total_output_tokens=2500,
            model_name="model",
            started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ended_at=datetime(2026, 1, 1, 0, 1, 40, tzinfo=timezone.utc),
        )
    )

    assert metrics["benchmark_run_cost_usd"] == 1.25
    assert metrics["cost_per_doc"] == 0.25
    assert metrics["cost_per_1k_output_tokens"] == 0.5


def test_gemini_cost_formulas() -> None:
    metrics = compute_gemini_cost_metrics(
        GeminiCostInputs(
            total_docs=4,
            total_input_tokens=1_000_000,
            total_visible_output_tokens=10_000,
            total_billable_output_tokens=20_000,
            total_thinking_tokens=10_000,
            input_token_rate_per_1m=0.50,
            output_token_rate_per_1m=3.00,
            model_name="gemini-3-flash-preview",
            thinking_level="medium",
            media_resolution="medium",
        )
    )

    assert metrics["pricing_mode"] == "google_generative_ai_token_usage"
    assert metrics["input_cost_usd"] == 0.50
    assert metrics["output_cost_usd"] == 0.06
    assert metrics["benchmark_run_cost_usd"] == 0.56
    assert metrics["cost_per_doc"] == 0.14
    assert round(metrics["cost_per_1k_billable_output_tokens"], 3) == 0.028


def test_client_latency_summary() -> None:
    summary = summarize_client_latency(
        [
            {"client_e2e_latency_s": 1, "client_ttft_s": 0.2, "client_decode_s": 0.8},
            {"client_e2e_latency_s": 3, "client_ttft_s": 0.4, "client_decode_s": 2.6},
        ]
    )

    assert summary["client_e2e_latency_s"]["mean"] == 2
    assert summary["client_e2e_latency_s"]["p50"] == 2
    assert summary["client_ttft_s"]["mean"] == 0.30000000000000004
    assert summary["client_output_tokens_per_second"]["count"] == 0
