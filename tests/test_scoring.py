from __future__ import annotations

from claimbench_benchmark.infrastructure.services.scoring_aggregates import aggregate_sample_metrics
from claimbench_benchmark.infrastructure.services.scoring_flatten import flatten_scalar_leaves
from claimbench_benchmark.infrastructure.services.scoring_normalize import normalize_value
from claimbench_benchmark.infrastructure.services.claim_scorer import score_prediction, value_similarity


def test_flatten_scalar_leaves_skips_nulls_and_indexes_arrays() -> None:
    leaves = flatten_scalar_leaves(
        {
            "vendor": "A",
            "taxId": None,
            "patients": [
                {
                    "firstName": "Jane",
                    "services": [{"modifiers": ["LT", "25"], "charge": 1000}],
                }
            ],
        }
    )

    assert leaves == {
        "vendor": "A",
        "patients[0].firstName": "Jane",
        "patients[0].services[0].modifiers[0]": "LT",
        "patients[0].services[0].modifiers[1]": "25",
        "patients[0].services[0].charge": 1000,
    }


def test_normalization_examples() -> None:
    assert normalize_value("patients[0].dob", "03/20/71") == "1971-03-20"
    assert normalize_value("patients[0].services[0].dos", "2025-09-02T00:00:00.000Z") == "2025-09-02"
    assert normalize_value("patients[0].firstName", " jane  ann ") == "JANE ANN"
    assert normalize_value("taxId", "20 510 6086") == "205106086"
    assert normalize_value("patients[0].services[0].charge", "$200.00") == 20000
    assert normalize_value("patients[0].services[0].modifiers[0]", " lt ") == "LT"


def test_quality_metric_math() -> None:
    ground_truth = {
        "vendor": "Adam Bressler",
        "patients": [{"firstName": "Jane", "services": [{"charge": 20000}]}],
    }
    prediction = {
        "vendor": "adam bressler",
        "facility": "extra",
        "patients": [{"firstName": "Jane", "services": [{"charge": "$200.00"}]}],
    }

    metrics = score_prediction(prediction=prediction, ground_truth=ground_truth)

    assert metrics.tp == 3
    assert metrics.fp == 1
    assert metrics.fn == 0
    assert metrics.key_precision == 0.75
    assert metrics.key_recall == 1.0
    assert round(metrics.key_f1, 4) == 0.8571
    assert metrics.value_similarity_score == 1.0
    assert metrics.null_hallucination_count == 1
    assert metrics.null_field_counts["facility"]["null_hallucination_count"] == 1


def test_null_hallucination_counts_expected_null_concrete_prediction() -> None:
    metrics = score_prediction(
        ground_truth={
            "vendor": "Vendor",
            "facility": None,
            "invoiceNumber": "123",
            "taxId": "999",
            "patients": [],
        },
        prediction={
            "vendor": "Vendor",
            "facility": "Random Hospital",
            "invoiceNumber": "123",
            "taxId": "999",
            "patients": [],
        },
    )

    assert metrics.null_evaluable is True
    assert metrics.null_expected_count == 1
    assert metrics.null_hallucination_count == 1
    assert metrics.null_abstention_count == 0
    assert metrics.null_hallucination_rate == 1.0
    assert metrics.null_specificity == 0.0


def test_null_specificity_counts_null_missing_empty_and_placeholder_prediction() -> None:
    metrics = score_prediction(
        ground_truth={
            "vendor": "Vendor",
            "facility": None,
            "invoiceNumber": "",
            "taxId": "N/A",
            "patients": [],
        },
        prediction={
            "vendor": "Vendor",
            "facility": None,
            "taxId": "not available",
            "patients": [],
        },
    )

    assert metrics.null_expected_count == 3
    assert metrics.null_abstention_count == 3
    assert metrics.null_hallucination_count == 0
    assert metrics.null_hallucination_rate == 0.0
    assert metrics.null_specificity == 1.0


def test_missing_nullable_ground_truth_key_can_be_hallucinated() -> None:
    metrics = score_prediction(
        ground_truth={
            "vendor": "Vendor",
            "facility": "Facility",
            "invoiceNumber": "123",
            "patients": [],
        },
        prediction={
            "vendor": "Vendor",
            "facility": "Facility",
            "invoiceNumber": "123",
            "taxId": "999",
            "patients": [],
        },
    )

    assert metrics.null_expected_count == 1
    assert metrics.null_hallucination_count == 1
    assert metrics.null_field_counts["taxId"]["null_hallucination_count"] == 1


def test_present_ground_truth_missing_prediction_is_not_in_null_denominator() -> None:
    metrics = score_prediction(
        ground_truth={
            "vendor": "Vendor",
            "facility": "Facility",
            "invoiceNumber": "123",
            "taxId": "999",
            "patients": [],
        },
        prediction={
            "vendor": "Vendor",
            "facility": "Facility",
            "invoiceNumber": "123",
            "patients": [],
        },
    )

    assert metrics.null_expected_count == 0
    assert metrics.null_hallucination_count == 0
    assert metrics.null_hallucination_rate is None
    assert metrics.null_specificity is None


def test_null_modifiers_are_scored_once_per_service() -> None:
    metrics = score_prediction(
        ground_truth={
            "vendor": "Vendor",
            "facility": "Facility",
            "invoiceNumber": "123",
            "taxId": "999",
            "patients": [
                {
                    "firstName": "Jane",
                    "lastName": "Doe",
                    "middleName": "A",
                    "hospitalAdmitDate": "2025-01-01",
                    "hospitalReleaseDate": "2025-01-02",
                    "dob": "1980-01-01",
                    "physician": "Dr Smith",
                    "gender": "F",
                    "services": [
                        {
                            "dos": "2025-01-03",
                            "cptCode": "99213",
                            "modifiers": None,
                            "charge": 1000,
                        }
                    ],
                }
            ],
        },
        prediction={
            "vendor": "Vendor",
            "facility": "Facility",
            "invoiceNumber": "123",
            "taxId": "999",
            "patients": [
                {
                    "firstName": "Jane",
                    "lastName": "Doe",
                    "middleName": "A",
                    "hospitalAdmitDate": "2025-01-01",
                    "hospitalReleaseDate": "2025-01-02",
                    "dob": "1980-01-01",
                    "physician": "Dr Smith",
                    "gender": "F",
                    "services": [
                        {
                            "dos": "2025-01-03",
                            "cptCode": "99213",
                            "modifiers": ["LT", "25"],
                            "charge": 1000,
                        }
                    ],
                }
            ],
        },
    )

    assert metrics.null_expected_count == 1
    assert metrics.null_hallucination_count == 1
    assert metrics.null_field_counts["patients.services.modifiers"]["null_expected_count"] == 1


def test_missing_patient_or_service_parent_is_excluded_from_null_scoring() -> None:
    metrics = score_prediction(
        ground_truth={
            "vendor": "Vendor",
            "facility": "Facility",
            "invoiceNumber": "123",
            "taxId": "999",
            "patients": [
                {
                    "middleName": None,
                    "services": [{"modifiers": None, "charge": 1000}],
                }
            ],
        },
        prediction={
            "vendor": "Vendor",
            "facility": "Facility",
            "invoiceNumber": "123",
            "taxId": "999",
            "patients": [],
        },
    )

    assert metrics.null_expected_count == 0
    assert metrics.null_hallucination_count == 0


def test_invalid_prediction_is_not_null_evaluable() -> None:
    metrics = score_prediction(
        prediction=None,
        ground_truth={
            "vendor": "Vendor",
            "facility": None,
            "patients": [],
        },
    )

    assert metrics.null_evaluable is False
    assert metrics.null_expected_count == 0
    assert metrics.null_hallucination_rate is None
    assert metrics.null_specificity is None


def test_value_similarity_is_fuzzy_only_for_vendor_and_facility() -> None:
    assert value_similarity("vendor", "ADAM BRESSLER MD", "ADAM BRESSLER") >= 0.80
    assert value_similarity("facility", "MUSCOGEE COUNTY", "MUSCOGEE COUNTY JAIL") >= 0.80
    assert value_similarity("taxId", "205106086", "205106087") == 0.0
    assert value_similarity("patients[0].firstName", "CHRIS", "CHRISTOPHER") == 0.0
    assert value_similarity("patients[0].physician", "JANE SMITH", "JANET SMITH") == 0.0
    assert value_similarity("patients[0].gender", "M", "F") == 0.0
    assert value_similarity("patients[0].services[0].cptCode", "99213", "99214") == 0.0
    assert value_similarity("patients[0].services[0].modifiers[0]", "LT", "RT") == 0.0
    assert value_similarity("patients[0].services[0].charge", 20000, 20001) == 0.0


def test_aggregation_reports_category_and_overall_macro() -> None:
    result = aggregate_sample_metrics(
        [
            {
                "category": "a",
                "tp": 2,
                "fp": 0,
                "fn": 1,
                "key_precision": 1.0,
                "key_recall": 0.5,
                "key_f1": 0.6667,
                "value_similarity_score": 1.0,
                "nullable_slot_count": 2,
                "null_expected_count": 2,
                "null_abstention_count": 1,
                "null_hallucination_count": 1,
                "null_hallucination_rate": 0.5,
                "null_specificity": 0.5,
                "null_field_counts": {
                    "facility": {
                        "null_expected_count": 2,
                        "null_abstention_count": 1,
                        "null_hallucination_count": 1,
                    }
                },
            },
            {
                "category": "b",
                "tp": 1,
                "fp": 1,
                "fn": 0,
                "key_precision": 0.5,
                "key_recall": 1.0,
                "key_f1": 0.6667,
                "value_similarity_score": 0.0,
                "nullable_slot_count": 1,
                "null_expected_count": 0,
                "null_abstention_count": 0,
                "null_hallucination_count": 0,
                "null_hallucination_rate": None,
                "null_specificity": None,
                "null_field_counts": {},
            },
        ]
    )

    assert len(result.category_rows) == 2
    assert result.global_metrics["doc_count"] == 2
    assert result.global_metrics["category_count"] == 2
    assert result.global_metrics["overall_macro"]["key_precision"] == 0.75
    assert result.global_metrics["overall_macro"]["value_similarity_score"] == 0.5
    assert result.global_metrics["overall_macro"]["null_hallucination_rate"] == 0.5
    assert result.global_metrics["overall_macro"]["null_specificity"] == 0.5
    assert result.category_rows[0]["null_expected_count"] == 2
    assert result.null_field_rows == [
        {
            "category": "a",
            "field": "facility",
            "null_expected_count": 2,
            "null_abstention_count": 1,
            "null_hallucination_count": 1,
            "null_hallucination_rate": 0.5,
            "null_specificity": 0.5,
        }
    ]
    assert set(result.global_metrics) == {"doc_count", "category_count", "overall_macro"}
