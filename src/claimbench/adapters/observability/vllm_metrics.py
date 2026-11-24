from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import mean
from typing import Any

import httpx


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
_PROMETHEUS_SAMPLE_RE = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)"
    r"(?:\{(?P<labels>[^}]*)\})?"
    r"\s+(?P<value>[-+0-9.eE]+)"
    r"(?:\s+\d+)?$"
)
_LABEL_RE = re.compile(r'(?P<key>[A-Za-z_][A-Za-z0-9_]*)="(?P<value>(?:\\.|[^"\\])*)"')

PRESSURE_GAUGE_METRICS = {
    "vllm:num_requests_running": "vllm_num_requests_running",
    "vllm:num_requests_waiting": "vllm_num_requests_waiting",
    "vllm:num_requests_swapped": "vllm_num_requests_swapped",
    "vllm:kv_cache_usage_perc": "vllm_kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc": "vllm_kv_cache_usage_perc",
}
PRESSURE_MAX_GAUGE_FIELDS = {"vllm_kv_cache_usage_perc"}
PRESSURE_COUNTER_METRICS = {
    "vllm:num_preemptions_total": "vllm_num_preemptions_total",
    "vllm:prompt_tokens_total": "vllm_prompt_tokens_total",
    "vllm:generation_tokens_total": "vllm_generation_tokens_total",
    "vllm:prefix_cache_queries": "vllm_prefix_cache_queries",
    "vllm:prefix_cache_hits": "vllm_prefix_cache_hits",
    "vllm:gpu_prefix_cache_queries": "vllm_gpu_prefix_cache_queries",
    "vllm:gpu_prefix_cache_hits": "vllm_gpu_prefix_cache_hits",
    "vllm:spec_decode_num_accepted_tokens": "vllm_spec_decode_num_accepted_tokens",
    "vllm:spec_decode_num_accepted_tokens_total": "vllm_spec_decode_num_accepted_tokens",
    "vllm:spec_decode_num_draft_tokens": "vllm_spec_decode_num_draft_tokens",
    "vllm:spec_decode_num_draft_tokens_total": "vllm_spec_decode_num_draft_tokens",
    "vllm:spec_decode_num_drafts": "vllm_spec_decode_num_drafts",
    "vllm:spec_decode_num_drafts_total": "vllm_spec_decode_num_drafts",
}
PRESSURE_HISTOGRAM_METRICS = {
    "vllm:e2e_request_latency_seconds": "vllm_server_e2e_latency",
    "vllm:time_to_first_token_seconds": "vllm_server_ttft",
    "vllm:request_queue_time_seconds": "vllm_server_queue",
    "vllm:request_prefill_time_seconds": "vllm_server_prefill",
    "vllm:request_decode_time_seconds": "vllm_server_decode",
    "vllm:request_time_per_output_token_seconds": "vllm_server_time_per_output_token",
    "vllm:inter_token_latency_seconds": "vllm_server_inter_token_latency",
}
WAITING_BY_REASON_METRIC = "vllm:num_requests_waiting_by_reason"


@dataclass(frozen=True)
class HistogramTotals:
    count: float = 0.0
    total_sum: float = 0.0


@dataclass(frozen=True)
class PrometheusSample:
    name: str
    labels: dict[str, str]
    value: float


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


def parse_prometheus_samples(text: str) -> list[PrometheusSample]:
    samples: list[PrometheusSample] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROMETHEUS_SAMPLE_RE.match(line)
        if not match:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        samples.append(
            PrometheusSample(
                name=match.group("name"),
                labels=_parse_labels(match.group("labels") or ""),
                value=value,
            )
        )
    return samples


def parse_pressure_snapshot(text: str) -> dict[str, Any]:
    """Parse vLLM pressure metrics from Prometheus text.

    This parser is intentionally separate from ``parse_metric_snapshot`` because
    concurrent runs need process-level gauges/counters/histograms, not exact
    single-request histogram attribution.
    """
    snapshot: dict[str, Any] = {
        "gauges": {},
        "counters": {},
        "histograms": {},
        "waiting_by_reason": {},
    }
    for sample in parse_prometheus_samples(text):
        if sample.name == WAITING_BY_REASON_METRIC:
            _add_waiting_reason(snapshot["waiting_by_reason"], sample)
            continue

        gauge_field = PRESSURE_GAUGE_METRICS.get(sample.name)
        if gauge_field is not None:
            _add_gauge(snapshot["gauges"], gauge_field, sample.value)
            continue

        counter_field = PRESSURE_COUNTER_METRICS.get(sample.name)
        if counter_field is not None:
            snapshot["counters"][counter_field] = (
                snapshot["counters"].get(counter_field, 0.0) + sample.value
            )
            continue

        histogram_name, suffix = _histogram_base_and_suffix(sample.name)
        if histogram_name in PRESSURE_HISTOGRAM_METRICS and suffix is not None:
            field = PRESSURE_HISTOGRAM_METRICS[histogram_name]
            totals = snapshot["histograms"].setdefault(field, {"count": 0.0, "sum": 0.0})
            totals[suffix] += sample.value
    return snapshot


def flatten_pressure_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    row.update(snapshot.get("gauges", {}))
    waiting_by_reason = snapshot.get("waiting_by_reason") or {}
    if waiting_by_reason:
        row["vllm_num_requests_waiting_by_reason"] = waiting_by_reason
    return row


def summarize_pressure_batch(
    *,
    before: dict[str, Any],
    after: dict[str, Any],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    snapshots = [before, *samples, after]
    summary: dict[str, Any] = {
        "vllm_pressure_metrics_scope": "concurrency_batch",
    }

    for field in PRESSURE_GAUGE_METRICS.values():
        max_value = _max_snapshot_gauge(snapshots, field)
        summary[f"vllm_max_{field.removeprefix('vllm_')}"] = max_value

    summary["vllm_waiting_by_reason_max"] = _waiting_by_reason_max(snapshots)

    for field in set(PRESSURE_COUNTER_METRICS.values()):
        summary[f"{field}_delta"] = _counter_delta(before, after, field)

    for field in PRESSURE_HISTOGRAM_METRICS.values():
        count_delta, sum_delta = _histogram_delta(before, after, field)
        summary[f"{field}_count"] = count_delta
        summary[f"{field}_sum_s"] = sum_delta
        summary[f"{field}_mean_s"] = _safe_divide(sum_delta, count_delta)

    _add_derived_pressure_metrics(summary)
    _add_pressure_aliases(summary)
    return summary


def summarize_pressure_run(
    batch_rows: list[dict[str, Any]],
    *,
    sample_count: int,
    concurrency: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "vllm_pressure_metrics_scope": "run",
        "batch_count": len(batch_rows),
        "sample_count": sample_count,
        "benchmark_concurrency": concurrency,
    }
    for row in batch_rows:
        for key, value in row.items():
            if not isinstance(value, (int, float)):
                continue
            if key.endswith("_delta") or key.endswith("_count") or key.endswith("_sum_s"):
                summary[key] = summary.get(key, 0.0) + float(value)
            elif key.startswith("vllm_max_"):
                current = summary.get(key)
                summary[key] = float(value) if current is None else max(float(current), float(value))

    summary["vllm_waiting_by_reason_max"] = _merge_waiting_by_reason_max(batch_rows)
    _add_derived_pressure_metrics(summary)
    _add_pressure_aliases(summary)
    return summary


def _parse_labels(label_text: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    for match in _LABEL_RE.finditer(label_text):
        labels[match.group("key")] = (
            match.group("value")
            .replace(r"\\", "\\")
            .replace(r"\"", '"')
            .replace(r"\n", "\n")
        )
    return labels


def _histogram_base_and_suffix(name: str) -> tuple[str, str | None]:
    if name.endswith("_count"):
        return name[: -len("_count")], "count"
    if name.endswith("_sum"):
        return name[: -len("_sum")], "sum"
    return name, None


def _add_waiting_reason(values: dict[str, float], sample: PrometheusSample) -> None:
    reason = (
        sample.labels.get("reason")
        or sample.labels.get("waiting_reason")
        or sample.labels.get("state")
        or _label_identity(sample.labels)
        or "unknown"
    )
    values[reason] = values.get(reason, 0.0) + sample.value


def _label_identity(labels: dict[str, str]) -> str:
    ignored = {"model_name", "model", "engine"}
    parts = [
        f"{key}={value}"
        for key, value in sorted(labels.items())
        if key not in ignored
    ]
    return ",".join(parts)


def _add_gauge(values: dict[str, float], field: str, value: float) -> None:
    if field in PRESSURE_MAX_GAUGE_FIELDS:
        values[field] = max(values.get(field, value), value)
    else:
        values[field] = values.get(field, 0.0) + value


def _max_snapshot_gauge(snapshots: list[dict[str, Any]], field: str) -> float | None:
    values = [
        float(snapshot.get("gauges", {}).get(field))
        for snapshot in snapshots
        if snapshot.get("gauges", {}).get(field) is not None
    ]
    if not values:
        return None
    return max(values)


def _waiting_by_reason_max(snapshots: list[dict[str, Any]]) -> dict[str, float]:
    maxes: dict[str, float] = {}
    for snapshot in snapshots:
        for reason, value in (snapshot.get("waiting_by_reason") or {}).items():
            maxes[str(reason)] = max(maxes.get(str(reason), 0.0), float(value))
    return maxes


def _merge_waiting_by_reason_max(batch_rows: list[dict[str, Any]]) -> dict[str, float]:
    maxes: dict[str, float] = {}
    for row in batch_rows:
        waiting_by_reason = row.get("vllm_waiting_by_reason_max")
        if not isinstance(waiting_by_reason, dict):
            continue
        for reason, value in waiting_by_reason.items():
            maxes[str(reason)] = max(maxes.get(str(reason), 0.0), float(value))
    return maxes


def _counter_delta(before: dict[str, Any], after: dict[str, Any], field: str) -> float | None:
    before_value = before.get("counters", {}).get(field)
    after_value = after.get("counters", {}).get(field)
    if before_value is None or after_value is None:
        return None
    delta = float(after_value) - float(before_value)
    return delta if delta >= 0 else None


def _histogram_delta(
    before: dict[str, Any],
    after: dict[str, Any],
    field: str,
) -> tuple[float | None, float | None]:
    before_totals = before.get("histograms", {}).get(field, {})
    after_totals = after.get("histograms", {}).get(field, {})
    before_count = before_totals.get("count")
    after_count = after_totals.get("count")
    before_sum = before_totals.get("sum")
    after_sum = after_totals.get("sum")
    if before_count is None or after_count is None or before_sum is None or after_sum is None:
        return None, None
    count_delta = float(after_count) - float(before_count)
    sum_delta = float(after_sum) - float(before_sum)
    if count_delta < 0 or sum_delta < 0:
        return None, None
    return count_delta, sum_delta


def _add_derived_pressure_metrics(summary: dict[str, Any]) -> None:
    accepted = summary.get("vllm_spec_decode_num_accepted_tokens_delta")
    drafted = summary.get("vllm_spec_decode_num_draft_tokens_delta")
    drafts = summary.get("vllm_spec_decode_num_drafts_delta")
    prefix_queries = summary.get("vllm_prefix_cache_queries_delta")
    prefix_hits = summary.get("vllm_prefix_cache_hits_delta")
    gpu_prefix_queries = summary.get("vllm_gpu_prefix_cache_queries_delta")
    gpu_prefix_hits = summary.get("vllm_gpu_prefix_cache_hits_delta")

    summary["vllm_spec_acceptance_rate"] = _safe_divide(accepted, drafted)
    summary["vllm_spec_mean_acceptance_length"] = (
        None if _safe_divide(accepted, drafts) is None else 1 + _safe_divide(accepted, drafts)
    )
    summary["vllm_prefix_cache_hit_rate"] = _safe_divide(prefix_hits, prefix_queries)
    summary["vllm_gpu_prefix_cache_hit_rate"] = _safe_divide(
        gpu_prefix_hits,
        gpu_prefix_queries,
    )


def _add_pressure_aliases(summary: dict[str, Any]) -> None:
    summary["preemption_delta"] = summary.get("vllm_num_preemptions_total_delta")
    summary["max_kv_cache_usage_perc"] = summary.get("vllm_max_kv_cache_usage_perc")
    summary["max_requests_running"] = summary.get("vllm_max_num_requests_running")
    summary["max_requests_waiting"] = summary.get("vllm_max_num_requests_waiting")
    summary["max_requests_swapped"] = summary.get("vllm_max_num_requests_swapped")


def _safe_divide(numerator: Any, denominator: Any) -> float | None:
    if numerator is None or denominator in {None, 0, 0.0}:
        return None
    return float(numerator) / float(denominator)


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
