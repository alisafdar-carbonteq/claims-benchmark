from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Any


QUALITY_FIELDS = ("key_precision", "key_recall", "key_f1", "value_similarity_score")


@dataclass(frozen=True)
class AggregationResult:
    category_rows: list[dict[str, Any]]
    global_metrics: dict[str, Any]


def aggregate_sample_metrics(sample_rows: list[dict[str, Any]]) -> AggregationResult:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sample_rows:
        by_category[str(row["category"])].append(row)

    category_rows: list[dict[str, Any]] = []
    for category, rows in sorted(by_category.items()):
        metrics = _macro_metrics(rows)
        metrics.update(
            {
                "category": category,
                "doc_count": len(rows),
                "tp": sum(int(row.get("tp", 0)) for row in rows),
                "fp": sum(int(row.get("fp", 0)) for row in rows),
                "fn": sum(int(row.get("fn", 0)) for row in rows),
            }
        )
        category_rows.append(metrics)

    total_tp = sum(row["tp"] for row in category_rows)
    total_fp = sum(row["fp"] for row in category_rows)
    total_fn = sum(row["fn"] for row in category_rows)
    micro_precision = _safe_divide(total_tp, total_tp + total_fp)
    micro_recall = _safe_divide(total_tp, total_tp + total_fn)
    micro_f1 = _safe_divide(2 * micro_precision * micro_recall, micro_precision + micro_recall)

    global_metrics = {
        "doc_count": len(sample_rows),
        "category_count": len(category_rows),
        "overall_macro": {
            field: mean([row[field] for row in category_rows]) if category_rows else 0.0
            for field in QUALITY_FIELDS
        },
        "overall_micro": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "key_precision": micro_precision,
            "key_recall": micro_recall,
            "key_f1": micro_f1,
        },
    }
    return AggregationResult(category_rows=category_rows, global_metrics=global_metrics)


def _macro_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        field: mean(float(row.get(field, 0.0)) for row in rows) if rows else 0.0
        for field in QUALITY_FIELDS
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator
