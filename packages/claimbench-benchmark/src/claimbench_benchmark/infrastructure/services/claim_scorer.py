from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

from claimbench_benchmark.application.ports.benchmark_port import Scorer
from claimbench_benchmark.infrastructure.services.scoring_flatten import flatten_scalar_leaves
from claimbench_benchmark.infrastructure.services.scoring_normalize import normalize_value


ROOT_NULLABLE_FIELDS = ("vendor", "facility", "invoiceNumber", "taxId")
PATIENT_NULLABLE_FIELDS = (
    "firstName",
    "lastName",
    "middleName",
    "hospitalAdmitDate",
    "hospitalReleaseDate",
    "dob",
    "physician",
    "gender",
)
SERVICE_NULLABLE_FIELDS = ("dos", "cptCode", "modifiers")
MISSING_TEXT_VALUES = {"", "n/a", "na", "not available", "null", "none"}
MISSING = object()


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
    nullable_slot_count: int
    null_expected_count: int
    null_abstention_count: int
    null_hallucination_count: int
    null_hallucination_rate: float | None
    null_specificity: float | None
    null_evaluable: bool
    null_field_counts: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClaimScorer(Scorer):
    def score(
        self,
        *,
        prediction: dict[str, Any] | None,
        ground_truth: dict[str, Any],
    ) -> QualityMetrics:
        return score_prediction(prediction=prediction, ground_truth=ground_truth)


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
    null_metrics = _null_hallucination_metrics(
        prediction=prediction,
        ground_truth=ground_truth,
    )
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
        **null_metrics,
    )


def value_similarity(path: str, predicted_value: Any, expected_value: Any) -> float:
    if predicted_value == expected_value:
        return 1.0
    if not _fuzzy_match_path(path):
        return 0.0
    return SequenceMatcher(None, str(predicted_value), str(expected_value)).ratio()


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _fuzzy_match_path(path: str) -> bool:
    field = path.rsplit(".", maxsplit=1)[-1]
    field = field.split("[", maxsplit=1)[0]
    return field in {"vendor", "facility"}


def _null_hallucination_metrics(
    *,
    prediction: dict[str, Any] | None,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:
    if prediction is None:
        return {
            "nullable_slot_count": 0,
            "null_expected_count": 0,
            "null_abstention_count": 0,
            "null_hallucination_count": 0,
            "null_hallucination_rate": None,
            "null_specificity": None,
            "null_evaluable": False,
            "null_field_counts": {},
        }

    counts = {
        "nullable_slot_count": 0,
        "null_expected_count": 0,
        "null_abstention_count": 0,
        "null_hallucination_count": 0,
    }
    field_counts: dict[str, dict[str, int]] = {}

    for field in ROOT_NULLABLE_FIELDS:
        _score_nullable_slot(
            field=field,
            expected_value=_dict_value(ground_truth, field),
            predicted_value=_dict_value(prediction, field),
            counts=counts,
            field_counts=field_counts,
        )

    ground_truth_patients = _list_value(ground_truth, "patients")
    predicted_patients = _list_value(prediction, "patients")
    for patient_index, ground_truth_patient in enumerate(ground_truth_patients):
        predicted_patient = _indexed_dict(predicted_patients, patient_index)
        if predicted_patient is None:
            continue

        for field in PATIENT_NULLABLE_FIELDS:
            _score_nullable_slot(
                field=f"patients.{field}",
                expected_value=_dict_value(ground_truth_patient, field),
                predicted_value=_dict_value(predicted_patient, field),
                counts=counts,
                field_counts=field_counts,
            )

        ground_truth_services = _list_value(ground_truth_patient, "services")
        predicted_services = _list_value(predicted_patient, "services")
        for service_index, ground_truth_service in enumerate(ground_truth_services):
            predicted_service = _indexed_dict(predicted_services, service_index)
            if predicted_service is None:
                continue
            for field in SERVICE_NULLABLE_FIELDS:
                _score_nullable_slot(
                    field=f"patients.services.{field}",
                    expected_value=_dict_value(ground_truth_service, field),
                    predicted_value=_dict_value(predicted_service, field),
                    counts=counts,
                    field_counts=field_counts,
                )

    null_expected_count = counts["null_expected_count"]
    null_hallucination_count = counts["null_hallucination_count"]
    null_abstention_count = counts["null_abstention_count"]
    return {
        **counts,
        "null_hallucination_rate": (
            null_hallucination_count / null_expected_count if null_expected_count else None
        ),
        "null_specificity": null_abstention_count / null_expected_count if null_expected_count else None,
        "null_evaluable": True,
        "null_field_counts": field_counts,
    }


def _score_nullable_slot(
    *,
    field: str,
    expected_value: Any,
    predicted_value: Any,
    counts: dict[str, int],
    field_counts: dict[str, dict[str, int]],
) -> None:
    counts["nullable_slot_count"] += 1
    if not _is_missing(expected_value):
        return

    counts["null_expected_count"] += 1
    field_row = field_counts.setdefault(
        field,
        {
            "null_expected_count": 0,
            "null_abstention_count": 0,
            "null_hallucination_count": 0,
        },
    )
    field_row["null_expected_count"] += 1

    if _is_missing(predicted_value):
        counts["null_abstention_count"] += 1
        field_row["null_abstention_count"] += 1
        return

    counts["null_hallucination_count"] += 1
    field_row["null_hallucination_count"] += 1


def _dict_value(value: Any, key: str) -> Any:
    if not isinstance(value, dict):
        return MISSING
    return value.get(key, MISSING)


def _list_value(value: Any, key: str) -> list[Any]:
    child = _dict_value(value, key)
    return child if isinstance(child, list) else []


def _indexed_dict(values: list[Any], index: int) -> dict[str, Any] | None:
    if index >= len(values):
        return None
    value = values[index]
    return value if isinstance(value, dict) else None


def _is_missing(value: Any) -> bool:
    if value is MISSING or value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in MISSING_TEXT_VALUES
    if isinstance(value, list):
        return not value or all(_is_missing(child) for child in value)
    if isinstance(value, dict):
        return not value
    return False
