from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Any


CORE_QUALITY_FIELDS = ("key_precision", "key_recall", "key_f1", "value_similarity_score")
NULL_RATE_FIELDS = ("null_hallucination_rate", "null_specificity")
QUALITY_FIELDS = (*CORE_QUALITY_FIELDS, *NULL_RATE_FIELDS)
NULL_COUNT_FIELDS = (
    "nullable_slot_count",
    "null_expected_count",
    "null_abstention_count",
    "null_hallucination_count",
)
NULL_FIELD_METRIC_COLUMNS = (
    "category",
    "field",
    "null_expected_count",
    "null_abstention_count",
    "null_hallucination_count",
    "null_hallucination_rate",
    "null_specificity",
)


@dataclass(frozen=True)
class AggregationResult:
    category_rows: list[dict[str, Any]]
    global_metrics: dict[str, Any]
    null_field_rows: list[dict[str, Any]]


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
                **{
                    field: sum(_int_value(row.get(field)) for row in rows)
                    for field in NULL_COUNT_FIELDS
                },
            }
        )
        category_rows.append(metrics)

    global_metrics = {
        "doc_count": len(sample_rows),
        "category_count": len(category_rows),
        "overall_macro": {
            field: _mean_metric(category_rows, field)
            for field in QUALITY_FIELDS
        },
    }
    return AggregationResult(
        category_rows=category_rows,
        global_metrics=global_metrics,
        null_field_rows=_null_field_rows(sample_rows),
    )


def _macro_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        field: _mean_metric(rows, field)
        for field in QUALITY_FIELDS
    }


def _mean_metric(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [_float_or_none(row.get(field)) for row in rows]
    values = [value for value in values if value is not None]
    if values:
        return mean(values)
    return 0.0 if field in CORE_QUALITY_FIELDS else None


def _null_field_rows(sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_category_field: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {
            "null_expected_count": 0,
            "null_abstention_count": 0,
            "null_hallucination_count": 0,
        }
    )
    for row in sample_rows:
        category = str(row.get("category", ""))
        null_field_counts = row.get("null_field_counts")
        if not isinstance(null_field_counts, dict):
            continue
        for field, counts in null_field_counts.items():
            if not isinstance(field, str) or not isinstance(counts, dict):
                continue
            target = by_category_field[(category, field)]
            for count_field in target:
                target[count_field] += _int_value(counts.get(count_field))

    rows: list[dict[str, Any]] = []
    for (category, field), counts in sorted(by_category_field.items()):
        expected = counts["null_expected_count"]
        abstentions = counts["null_abstention_count"]
        hallucinations = counts["null_hallucination_count"]
        rows.append(
            {
                "category": category,
                "field": field,
                **counts,
                "null_hallucination_rate": hallucinations / expected if expected else None,
                "null_specificity": abstentions / expected if expected else None,
            }
        )
    return rows


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_value(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
