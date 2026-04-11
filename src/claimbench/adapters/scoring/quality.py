from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

from claimbench.adapters.scoring.flatten import flatten_scalar_leaves
from claimbench.adapters.scoring.normalize import normalize_value


@dataclass(frozen=True)
class QualityMetrics:
    tp: int
    fp: int
    fn: int
    key_precision: float
    key_recall: float
    key_f1: float
    value_similarity_score: float
    matched_key_count: int
    value_pass_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_prediction(
    *,
    prediction: dict[str, Any] | None,
    ground_truth: dict[str, Any],
    threshold: float = 0.80,
) -> QualityMetrics:
    prediction_leaves = flatten_scalar_leaves(prediction or {})
    ground_truth_leaves = flatten_scalar_leaves(ground_truth)

    predicted_paths = set(prediction_leaves)
    ground_truth_paths = set(ground_truth_leaves)
    matched_paths = sorted(predicted_paths & ground_truth_paths)

    tp = len(matched_paths)
    fp = len(predicted_paths - ground_truth_paths)
    fn = len(ground_truth_paths - predicted_paths)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    key_f1 = _safe_divide(2 * precision * recall, precision + recall)

    value_pass_count = 0
    for path in matched_paths:
        predicted_value = normalize_value(path, prediction_leaves[path])
        expected_value = normalize_value(path, ground_truth_leaves[path])
        similarity = value_similarity(path, predicted_value, expected_value)
        if similarity >= threshold:
            value_pass_count += 1

    value_score = _safe_divide(value_pass_count, len(matched_paths))
    return QualityMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        key_precision=precision,
        key_recall=recall,
        key_f1=key_f1,
        value_similarity_score=value_score,
        matched_key_count=len(matched_paths),
        value_pass_count=value_pass_count,
    )


def value_similarity(path: str, predicted_value: Any, expected_value: Any) -> float:
    if predicted_value == expected_value:
        return 1.0
    if _exact_only_path(path):
        return 0.0
    return SequenceMatcher(None, str(predicted_value), str(expected_value)).ratio()


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _exact_only_path(path: str) -> bool:
    field = path.rsplit(".", maxsplit=1)[-1]
    field = field.split("[", maxsplit=1)[0]
    return field in {
        "dos",
        "dob",
        "hospitalAdmitDate",
        "hospitalReleaseDate",
        "gender",
        "charge",
    }
