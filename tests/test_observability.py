from __future__ import annotations

from datetime import datetime, timezone

import pytest

from claimbench.adapters.observability.cost import (
    CostInputs,
    GoogleGenAICostInputs,
    compute_cost_metrics,
    compute_google_genai_cost_metrics,
)
from claimbench.adapters.observability.vllm_metrics import (
    diff_single_request,
    parse_metric_snapshot,
    parse_pressure_snapshot,
    summarize_client_latency,
    summarize_pressure_batch,
    summarize_pressure_run,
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


def test_vllm_pressure_parser_handles_labels_aliases_and_histograms() -> None:
    snapshot = parse_pressure_snapshot(
        """
        # HELP vllm:num_requests_running running requests
        vllm:num_requests_running{model_name="m"} 3
        vllm:num_requests_waiting{model_name="m"} 1
        vllm:num_requests_waiting_by_reason{model_name="m",reason="waiting_for_kv"} 1
        vllm:gpu_cache_usage_perc{model_name="m"} 0.82
        vllm:num_preemptions_total{model_name="m"} 5
        vllm:prompt_tokens_total{model_name="m"} 100
        vllm:spec_decode_num_accepted_tokens_total{model_name="m"} 10
        vllm:e2e_request_latency_seconds_count{model_name="m"} 2
        vllm:e2e_request_latency_seconds_sum{model_name="m"} 7
        """
    )

    assert snapshot["gauges"]["vllm_num_requests_running"] == 3
    assert snapshot["gauges"]["vllm_num_requests_waiting"] == 1
    assert snapshot["gauges"]["vllm_kv_cache_usage_perc"] == 0.82
    assert snapshot["waiting_by_reason"]["waiting_for_kv"] == 1
    assert snapshot["counters"]["vllm_num_preemptions_total"] == 5
    assert snapshot["counters"]["vllm_prompt_tokens_total"] == 100
    assert snapshot["counters"]["vllm_spec_decode_num_accepted_tokens"] == 10
    assert snapshot["histograms"]["vllm_server_e2e_latency"]["count"] == 2
    assert snapshot["histograms"]["vllm_server_e2e_latency"]["sum"] == 7


def test_vllm_pressure_batch_summary_computes_deltas_and_maxes() -> None:
    before = parse_pressure_snapshot(
        """
        vllm:num_preemptions_total 2
        vllm:prompt_tokens_total 100
        vllm:generation_tokens_total 40
        vllm:prefix_cache_queries 10
        vllm:prefix_cache_hits 2
        vllm:spec_decode_num_accepted_tokens_total 10
        vllm:spec_decode_num_draft_tokens_total 20
        vllm:spec_decode_num_drafts_total 5
        vllm:e2e_request_latency_seconds_count 4
        vllm:e2e_request_latency_seconds_sum 20
        """
    )
    after = parse_pressure_snapshot(
        """
        vllm:num_preemptions_total 3
        vllm:prompt_tokens_total 220
        vllm:generation_tokens_total 100
        vllm:prefix_cache_queries 16
        vllm:prefix_cache_hits 5
        vllm:spec_decode_num_accepted_tokens_total 25
        vllm:spec_decode_num_draft_tokens_total 50
        vllm:spec_decode_num_drafts_total 10
        vllm:e2e_request_latency_seconds_count 7
        vllm:e2e_request_latency_seconds_sum 29
        """
    )
    samples = [
        parse_pressure_snapshot(
            """
            vllm:num_requests_running 2
            vllm:num_requests_waiting_by_reason{reason="waiting_for_kv"} 1
            vllm:kv_cache_usage_perc 0.50
            """
        ),
        parse_pressure_snapshot(
            """
            vllm:num_requests_running 3
            vllm:num_requests_waiting_by_reason{reason="waiting_for_kv"} 2
            vllm:kv_cache_usage_perc 0.75
            """
        ),
    ]

    summary = summarize_pressure_batch(before=before, after=after, samples=samples)

    assert summary["vllm_num_preemptions_total_delta"] == 1
    assert summary["vllm_prompt_tokens_total_delta"] == 120
    assert summary["vllm_generation_tokens_total_delta"] == 60
    assert summary["vllm_max_num_requests_running"] == 3
    assert summary["vllm_max_kv_cache_usage_perc"] == 0.75
    assert summary["vllm_waiting_by_reason_max"] == {"waiting_for_kv": 2}
    assert summary["vllm_server_e2e_latency_count"] == 3
    assert summary["vllm_server_e2e_latency_sum_s"] == 9
    assert summary["vllm_server_e2e_latency_mean_s"] == 3
    assert summary["vllm_spec_acceptance_rate"] == 0.5
    assert summary["vllm_spec_mean_acceptance_length"] == 4
    assert summary["vllm_prefix_cache_hit_rate"] == 0.5
    assert summary["preemption_delta"] == 1

    run_summary = summarize_pressure_run([summary], sample_count=3, concurrency=3)
    assert run_summary["batch_count"] == 1
    assert run_summary["sample_count"] == 3
    assert run_summary["vllm_spec_acceptance_rate"] == pytest.approx(0.5)
    assert run_summary["max_requests_running"] == 3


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


def test_google_genai_cost_formulas() -> None:
    metrics = compute_google_genai_cost_metrics(
        GoogleGenAICostInputs(
            total_docs=4,
            total_input_tokens=1_000_000,
            total_visible_output_tokens=10_000,
            total_billable_output_tokens=20_000,
            total_thinking_tokens=10_000,
            input_token_rate_per_1m=0.50,
            output_token_rate_per_1m=3.00,
            model_name="gemma-4-31b-it",
            thinking_level="high",
            media_resolution="medium",
        )
    )

    assert metrics["pricing_mode"] == "google_generative_ai_token_usage"
    assert metrics["thinking_level"] == "high"
    assert metrics["input_cost_usd"] == 0.50
    assert metrics["output_cost_usd"] == 0.06
    assert metrics["benchmark_run_cost_usd"] == 0.56
    assert metrics["cost_per_doc"] == 0.14
    assert round(metrics["cost_per_1k_billable_output_tokens"], 3) == 0.028


def test_client_latency_summary() -> None:
    summary = summarize_client_latency(
        [
            {"client_e2e_latency_s": 1},
            {"client_e2e_latency_s": 3},
        ]
    )

    assert summary["client_e2e_latency_s"]["mean"] == 2
    assert summary["client_e2e_latency_s"]["p50"] == 2
