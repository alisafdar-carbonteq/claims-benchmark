from __future__ import annotations

from typing import Any


def score_review_prediction(
    *,
    prediction: dict[str, Any] | None,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:
    prediction_paths = set(flatten_scalar_leaves(prediction or {}))
    ground_truth_paths = set(flatten_scalar_leaves(ground_truth))
    true_positive = len(prediction_paths & ground_truth_paths)
    false_positive = len(prediction_paths - ground_truth_paths)
    false_negative = len(ground_truth_paths - prediction_paths)
    precision = safe_divide(true_positive, true_positive + false_positive)
    recall = safe_divide(true_positive, true_positive + false_negative)
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "key_precision": precision,
        "key_recall": recall,
        "key_f1": safe_divide(2 * precision * recall, precision + recall),
    }


def flatten_scalar_leaves(value: Any, *, prefix: str = "") -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        leaves: dict[str, Any] = {}
        for key, child in value.items():
            child_prefix = key if not prefix else f"{prefix}.{key}"
            leaves.update(flatten_scalar_leaves(child, prefix=child_prefix))
        return leaves
    if isinstance(value, list):
        leaves = {}
        for index, child in enumerate(value):
            leaves.update(flatten_scalar_leaves(child, prefix=f"{prefix}[{index}]"))
        return leaves
    if isinstance(value, (str, int, float, bool)) and value != "":
        return {prefix: value}
    return {}


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator
