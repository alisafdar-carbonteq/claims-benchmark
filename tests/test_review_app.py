from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from claimbench_review.presentation.http.app import create_app
from claimbench_review.application.services.review_query_service import ReviewAppError, _variant_label
from claimbench_review.infrastructure.services.review_application_factory import default_review_application


def test_review_app_loads_document_detail_and_recomputed_prompt(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path, qianfan_thinking=True)
    client = TestClient(create_app(repo))

    suites = client.get("/api/suites").json()
    assert suites == [
        {
            "suite_id": "suite-a",
            "name": "suite-a",
            "path": "data/runs/suite-a",
            "run_count": 1,
        }
    ]

    runs = client.get("/api/suites/suite-a/runs").json()
    assert runs[0]["label"] == "Qianfan-OCR (thinking)"

    categories = client.get("/api/suites/suite-a/runs/qianfan-run/categories").json()
    assert categories == [{"category": "cms-1500", "document_count": 1}]

    documents = client.get(
        "/api/suites/suite-a/runs/qianfan-run/documents",
        params={"category": "cms-1500"},
    ).json()
    assert documents[0]["sample_id"] == "cms-1500_doc1"
    assert documents[0]["has_pdf"] is True

    detail = client.get(
        "/api/suites/suite-a/runs/qianfan-run/documents/cms-1500_doc1"
    ).json()
    assert detail["ground_truth"]["vendor"] == "Vendor A"
    assert detail["prediction"]["parsed_json"]["vendor"] == "Vendor A"
    assert detail["prompt"]["source"] == "recomputed"
    assert detail["prompt"]["base_prompt"].endswith("<think>")
    assert "CMS-1500 context" in detail["prompt"]["base_prompt"]


def test_review_app_serves_only_declared_pdf_and_rejects_path_traversal(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    service = default_review_application(repo)
    with pytest.raises(ReviewAppError):
        service.list_runs("../outside")

    client = TestClient(create_app(repo))
    response = client.get("/api/suites/suite-a/runs/qianfan-run/documents/cms-1500_doc1/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.headers["content-disposition"].startswith("inline;")
    assert response.headers["cache-control"] == "no-store"
    assert response.content.startswith(b"%PDF")


def test_review_app_labels_google_gemma_thinking_levels() -> None:
    assert (
        _variant_label(
            {
                "model_name": "gemma-4-31b-it",
                "inference_backend": "google_genai",
                "google_thinking_level": "minimal",
            }
        )
        == "gemma-4-31b-it (no thinking)"
    )
    assert (
        _variant_label(
            {
                "model_name": "gemma-4-31b-it",
                "inference_backend": "google_genai",
                "google_thinking_level": "high",
            }
        )
        == "gemma-4-31b-it (thinking)"
    )


def test_review_record_is_saved_outside_benchmark_artifacts(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    run_dir = repo / "data" / "runs" / "suite-a" / "qianfan-run"
    original_predictions = (run_dir / "predictions.jsonl").read_text()
    client = TestClient(create_app(repo))

    response = client.post(
        "/api/suites/suite-a/runs/qianfan-run/documents/cms-1500_doc1/review-record",
        json={
            "edited_prompt": "Updated prompt text",
            "edited_prediction": _claim_with_omitted_optional_fields(vendor="Updated Vendor"),
        },
    )

    assert response.status_code == 200
    payload = response.json()
    record_path = repo / payload["record_path"]
    assert record_path.is_file()
    assert record_path.resolve().is_relative_to((repo / ".claimbench-review").resolve())
    record = json.loads(record_path.read_text())
    assert record["prompt"]["edited_prompt"] == "Updated prompt text"
    assert record["edited_prediction"]["parsed_json"]["vendor"] == "Updated Vendor"
    assert "firstName" not in record["edited_prediction"]["parsed_json"]["patients"][0]
    assert "lastName" not in record["edited_prediction"]["parsed_json"]["patients"][0]
    assert "parsed_prediction_hash" not in record["original_prediction"]
    assert record["original_prediction"]["parsed_json"] == _claim(vendor="Vendor A")
    assert record["document"]["sample_id"] == "cms-1500_doc1"
    assert (run_dir / "predictions.jsonl").read_text() == original_predictions


def test_review_record_rejects_invalid_prediction(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    client = TestClient(create_app(repo))

    response = client.post(
        "/api/suites/suite-a/runs/qianfan-run/documents/cms-1500_doc1/review-record",
        json={
            "edited_prompt": "Updated prompt text",
            "edited_prediction": {"vendor": "Missing patients"},
        },
    )

    assert response.status_code == 422
    assert not (repo / ".claimbench-review").exists()


def _fixture_repo(tmp_path: Path, *, qianfan_thinking: bool = False) -> Path:
    repo = tmp_path
    _write_prompts(repo)
    dataset_path = repo / "data" / "processed" / "sample-b" / "dataset.jsonl"
    pdf_path = repo / "data" / "raw" / "sample-b" / "CMS-1500" / "doc1.pdf"
    run_dir = repo / "data" / "runs" / "suite-a" / "qianfan-run"
    pdf_path.parent.mkdir(parents=True)
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    _write_jsonl(
        dataset_path,
        [
            {
                "sample_id": "cms-1500_doc1",
                "pdfClaimId": "doc1",
                "category": "cms-1500",
                "prompt_category": "cms-1500",
                "ground_truth": _claim(vendor="Vendor A"),
                "metadata": {
                    "source_pdf_path": "data/raw/sample-b/CMS-1500/doc1.pdf",
                },
            }
        ],
    )
    run_dir.mkdir(parents=True)
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model_name": "baidu/Qianfan-OCR",
                "dataset": "sample-b",
                "dataset_path": "data/processed/sample-b/dataset.jsonl",
                "inference_backend": "openai_vllm",
                "qianfan_thinking_active": qianfan_thinking,
            }
        )
    )
    _write_jsonl(
        run_dir / "predictions.jsonl",
        [
            {
                "sample_id": "cms-1500_doc1",
                "pdfClaimId": "doc1",
                "category": "cms-1500",
                "prompt_category": "cms-1500",
                "json_valid": True,
                "schema_valid": True,
                "raw_text": json.dumps(_claim(vendor="Vendor A")),
                "parsed_json": _claim(vendor="Vendor A"),
                "validation_errors": [],
            }
        ],
    )
    _write_jsonl(
        run_dir / "sample_metrics.jsonl",
        [
            {
                "sample_id": "cms-1500_doc1",
                "category": "cms-1500",
                "key_f1": 1.0,
                "value_similarity_score": 1.0,
                "null_specificity": 1.0,
            }
        ],
    )
    return repo


def _write_prompts(repo: Path) -> None:
    prompts = repo / "prompts"
    prompts.mkdir()
    (prompts / "shared_prompt.yaml").write_text(
        "\n".join(
            [
                "template: |",
                "  Base prompt for {document_class}.",
                "  {context}",
            ]
        )
    )
    (prompts / "cms-1500.yaml").write_text(
        "\n".join(
            [
                'document_class: "cms-1500"',
                "context: |",
                "  CMS-1500 context",
            ]
        )
    )


def _claim(*, vendor: str) -> dict[str, Any]:
    return {
        "vendor": vendor,
        "facility": None,
        "invoiceNumber": None,
        "taxId": None,
        "patients": [
            {
                "firstName": "Jane",
                "lastName": "Doe",
                "middleName": None,
                "hospitalAdmitDate": None,
                "hospitalReleaseDate": None,
                "dob": "1990-01-01",
                "physician": None,
                "gender": "F",
                "services": [
                    {
                        "dos": "2026-01-01",
                        "cptCode": "99213",
                        "modifiers": None,
                        "charge": 1000,
                    }
                ],
            }
        ],
    }


def _claim_with_omitted_optional_fields(*, vendor: str) -> dict[str, Any]:
    claim = _claim(vendor=vendor)
    del claim["patients"][0]["firstName"]
    del claim["patients"][0]["lastName"]
    return claim


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
