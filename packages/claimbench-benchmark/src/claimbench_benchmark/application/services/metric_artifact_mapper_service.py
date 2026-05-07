from __future__ import annotations

from typing import Any


TOKEN_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "billable_output_tokens",
    "thinking_tokens",
)
TOKEN_TOTAL_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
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
CLIENT_METRIC_FIELDS = ("client_e2e_latency_s",)


def usage_token_counts(usage: dict[str, Any]) -> dict[str, int]:
    completion_tokens = _int_usage(usage, "completion_tokens")
    billable_output_tokens = _int_usage(usage, "billable_output_tokens") or completion_tokens
    return {
        "prompt_tokens": _int_usage(usage, "prompt_tokens"),
        "completion_tokens": completion_tokens,
        "billable_output_tokens": billable_output_tokens,
        "thinking_tokens": _int_usage(usage, "thoughts_tokens"),
    }


def prediction_observability_fields(prediction: dict[str, Any]) -> dict[str, Any]:
    usage = prediction.get("usage")
    metadata = prediction.get("metadata")
    server_metrics = prediction.get("server_metrics")
    usage = usage if isinstance(usage, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    server_metrics = server_metrics if isinstance(server_metrics, dict) else {}

    fields: dict[str, Any] = {}
    for token_field in TOKEN_FIELDS:
        if token_field in usage:
            fields[token_field] = usage.get(token_field)
    if "thoughts_tokens" in usage and "thinking_tokens" not in fields:
        fields["thinking_tokens"] = usage.get("thoughts_tokens")
    for server_field in SERVER_METRIC_FIELDS:
        if server_field in server_metrics:
            fields[server_field] = server_metrics.get(server_field)
    for client_field in CLIENT_METRIC_FIELDS:
        if client_field in metadata:
            fields[client_field] = metadata.get(client_field)
    return fields


def _int_usage(usage: dict[str, Any], key: str) -> int:
    try:
        return int(usage.get(key) or 0)
    except (TypeError, ValueError):
        return 0
