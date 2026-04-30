from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import mean
from typing import Any

import httpx

from claimbench_benchmark.domain.model_client_response import ModelClientResponse
from claimbench_benchmark.application.ports.benchmark_port import ProviderLatencyCollector
from claimbench_core.infrastructure.services.settings import Settings


VLLM_METRIC_TO_OUTPUT_FIELD = {
    "vllm:e2e_request_latency_seconds": "server_e2e_latency_s",
    "vllm:time_to_first_token_seconds": "server_ttft_s",
    "vllm:request_queue_time_seconds": "server_queue_s",
    "vllm:request_prefill_time_seconds": "server_prefill_s",
    "vllm:request_decode_time_seconds": "server_decode_s",
    "vllm:request_time_per_output_token_seconds": "server_time_per_output_token_s",
}
CLIENT_LATENCY_FIELDS = (
    "client_e2e_latency_s",
)

_METRIC_RE = re.compile(r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[-+0-9.eE]+)$")


@dataclass(frozen=True)
class HistogramTotals:
    count: float = 0.0
    total_sum: float = 0.0


class VllmServerLatencyCollector(ProviderLatencyCollector):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def before_request(self) -> dict[str, HistogramTotals]:
        return parse_metric_snapshot(
            fetch_metrics_text(
                self.settings.vllm_metrics_url,
                timeout_seconds=min(self.settings.request_timeout_seconds, 10.0),
            )
        )

    def after_request(
        self,
        before: dict[str, HistogramTotals],
        response: ModelClientResponse,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        after = self.before_request()
        return diff_single_request(before, after), client_latency_metrics(response.metadata)

    def summarize(
        self,
        server_records: list[dict[str, Any]],
        client_records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "latency_mode": "openai_vllm_server_metrics",
            **summarize_server_latency(server_records),
            **summarize_client_latency(client_records),
        }


class ClientLatencyCollector(ProviderLatencyCollector):
    def before_request(self) -> None:
        return None

    def after_request(
        self,
        before: None,
        response: ModelClientResponse,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, client_latency_metrics(response.metadata)

    def summarize(
        self,
        server_records: list[dict[str, Any]],
        client_records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "latency_mode": "google_generative_ai_client_streaming",
            **summarize_client_latency(client_records),
        }


def fetch_metrics_text(metrics_url: str, *, timeout_seconds: float = 10.0) -> str:
    if not metrics_url:
        return ""
    response = httpx.get(metrics_url, timeout=timeout_seconds)
    response.raise_for_status()
    return response.text


def parse_metric_snapshot(text: str) -> dict[str, HistogramTotals]:
    partials: dict[str, dict[str, float]] = {
        metric: {"count": 0.0, "sum": 0.0} for metric in VLLM_METRIC_TO_OUTPUT_FIELD
    }
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_RE.match(line)
        if not match:
            continue
        name = match.group("name")
        try:
            value = float(match.group("value"))
        except ValueError:
            continue

        if name.endswith("_count"):
            base_name = name[: -len("_count")]
            if base_name in partials:
                partials[base_name]["count"] += value
        elif name.endswith("_sum"):
            base_name = name[: -len("_sum")]
            if base_name in partials:
                partials[base_name]["sum"] += value

    return {
        metric: HistogramTotals(count=values["count"], total_sum=values["sum"])
        for metric, values in partials.items()
    }


def diff_single_request(
    before: dict[str, HistogramTotals],
    after: dict[str, HistogramTotals],
) -> dict[str, Any]:
    inferred: dict[str, Any] = {}
    ambiguous = False

    for metric_name, output_field in VLLM_METRIC_TO_OUTPUT_FIELD.items():
        before_total = before.get(metric_name, HistogramTotals())
        after_total = after.get(metric_name, HistogramTotals())
        delta_count = after_total.count - before_total.count
        delta_sum = after_total.total_sum - before_total.total_sum

        if delta_count == 1:
            inferred[output_field] = delta_sum
        elif delta_count == 0:
            inferred[output_field] = None
        else:
            ambiguous = True
            inferred[output_field] = None

    inferred["server_metrics_ambiguous"] = ambiguous
    return inferred


def summarize_server_latency(records: list[dict[str, Any]]) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for field in VLLM_METRIC_TO_OUTPUT_FIELD.values():
        values = [
            float(record[field])
            for record in records
            if record.get(field) is not None and not record.get("server_metrics_ambiguous", False)
        ]
        summaries[field] = _summarize_values(values)
    return summaries


def summarize_client_latency(records: list[dict[str, Any]]) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for field in CLIENT_LATENCY_FIELDS:
        values = [
            float(record[field])
            for record in records
            if record.get(field) is not None
        ]
        summaries[field] = _summarize_values(values)
    return summaries


def client_latency_metrics(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "client_e2e_latency_s": metadata.get("client_e2e_latency_s"),
    }


def _summarize_values(values: list[float]) -> dict[str, float | int | None]:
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
