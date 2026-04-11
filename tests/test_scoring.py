from __future__ import annotations

from claimbench.adapters.scoring.flatten import flatten_scalar_leaves
from claimbench.adapters.scoring.normalize import normalize_value
from claimbench.adapters.scoring.quality import score_prediction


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
