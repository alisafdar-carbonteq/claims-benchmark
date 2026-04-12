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

    global_metrics = {
        "doc_count": len(sample_rows),
        "category_count": len(category_rows),
        "overall_macro": {
            field: mean([row[field] for row in category_rows]) if category_rows else 0.0
            for field in QUALITY_FIELDS
        },
    }
    return AggregationResult(category_rows=category_rows, global_metrics=global_metrics)


def _macro_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        field: mean(float(row.get(field, 0.0)) for row in rows) if rows else 0.0
        for field in QUALITY_FIELDS
    }

