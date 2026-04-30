from __future__ import annotations

from claimbench_benchmark.infrastructure.services.vllm_server_latency_collector import (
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


def test_client_latency_summary() -> None:
    summary = summarize_client_latency(
        [
            {"client_e2e_latency_s": 1},
            {"client_e2e_latency_s": 3},
        ]
    )

    assert summary["client_e2e_latency_s"]["mean"] == 2
    assert summary["client_e2e_latency_s"]["p50"] == 2
