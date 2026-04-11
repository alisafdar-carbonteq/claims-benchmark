from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class CostInputs:
    pod_compute_seconds: float
    pod_rate_per_second: float
    storage_proration_usd: float
    total_docs: int
    total_output_tokens: int
    model_name: str
    pod_gpu_sku: str = ""
    pod_region: str = ""
    pod_id: str = ""
    started_at: datetime | None = None
    ended_at: datetime | None = None


def compute_cost_metrics(inputs: CostInputs) -> dict[str, Any]:
    benchmark_run_cost_usd = (
        inputs.pod_compute_seconds * inputs.pod_rate_per_second + inputs.storage_proration_usd
    )
    return {
        "model_name": inputs.model_name,
        "pod_gpu_sku": inputs.pod_gpu_sku,
        "pod_region": inputs.pod_region,
        "pod_id": inputs.pod_id,
        "started_at": _format_dt(inputs.started_at),
        "ended_at": _format_dt(inputs.ended_at),
        "pod_compute_seconds": inputs.pod_compute_seconds,
        "pod_rate_per_second": inputs.pod_rate_per_second,
        "storage_proration_usd": inputs.storage_proration_usd,
        "benchmark_run_cost_usd": benchmark_run_cost_usd,
        "total_docs": inputs.total_docs,
        "total_output_tokens": inputs.total_output_tokens,
        "cost_per_doc": _safe_divide(benchmark_run_cost_usd, inputs.total_docs),
        "cost_per_1k_output_tokens": _safe_divide(
            benchmark_run_cost_usd, inputs.total_output_tokens / 1000
        ),
    }


def _safe_divide(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _format_dt(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()
