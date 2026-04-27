from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import orjson

from claimbench.sft.fch_cms1500 import (
    build_fch_cms1500_sft_dataset,
    deterministic_split_ids,
    unwrap_fch_ai_response,
)
from claimbench.utils.jsonl import read_jsonl


def test_unwrap_fch_ai_response_extracts_original_fields() -> None:
    claim = {"vendor": "V", "facility": None, "invoiceNumber": None, "taxId": None, "patients": []}
    payload = {
        "prediction": {
            "predictionId": "p1",
            "originalExtractedFields": claim,
        }
    }

    assert unwrap_fch_ai_response(payload) == claim
    assert unwrap_fch_ai_response(claim) == claim


def test_deterministic_split_ids_is_stable_and_disjoint() -> None:
    ids = [f"doc-{index}" for index in range(10)]

    train_a, validation_a = deterministic_split_ids(ids, validation_ratio=0.2, seed=3407)
    train_b, validation_b = deterministic_split_ids(reversed(ids), validation_ratio=0.2, seed=3407)

    assert train_a == train_b
    assert validation_a == validation_b
    assert len(train_a) == 8
    assert len(validation_a) == 2
    assert train_a.isdisjoint(validation_a)
    assert train_a | validation_a == set(ids)


def test_build_fch_cms1500_sft_dataset_writes_model_formats(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    csv_path = raw_dir / "CMS1500_documents.csv"
    claim = {"vendor": "V", "facility": None, "invoiceNumber": None, "taxId": None, "patients": []}
    _write_fch_csv(csv_path, [("doc-a", claim), ("doc-b", claim), ("doc-c", claim), ("doc-d", claim)])
    for pdf_claim_id in ("doc-a", "doc-b", "doc-c", "doc-d"):
        (raw_dir / f"{pdf_claim_id}.pdf").write_bytes(b"fake")

    def fake_renderer(
        pdf_path: Path,
        output_dir: Path,
        *,
        dpi: int,
        overwrite: bool = False,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / "001.png"
        image_path.write_bytes(b"png")
        return [image_path]

    result = build_fch_cms1500_sft_dataset(
        csv_path=csv_path,
        output_root=tmp_path / "sft",
        render_dpi=300,
        validation_ratio=0.25,
        seed=3407,
        renderer=fake_renderer,
    )

    assert result.total_rows == 4
    assert result.train_rows == 3
    assert result.validation_rows == 1

    gemma_rows = list(read_jsonl(result.files["gemma_train"]))
    qianfan_rows = list(read_jsonl(result.files["qianfan_train"]))
    validation_rows = list(read_jsonl(result.files["claimbench_validation"]))

    assert gemma_rows
    gemma_user = gemma_rows[0]["messages"][0]
    assert gemma_user["role"] == "user"
    assert [part["type"] for part in gemma_user["content"]][:2] == ["image", "text"]
    assert gemma_rows[0]["messages"][1]["content"][0]["text"] == gemma_rows[0]["target_json"]

    assert qianfan_rows
    assert qianfan_rows[0]["messages"][0]["content"].startswith("<image>\n")
    assert qianfan_rows[0]["images"][0].endswith("/001.png")

    assert validation_rows
    assert validation_rows[0]["category"] == "cms-1500"
    assert validation_rows[0]["metadata"]["split"] == "validation"


def _write_fch_csv(path: Path, rows: list[tuple[str, dict[str, Any]]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["pdfClaimId", "aiResponse", "documentClass"])
        writer.writeheader()
        for pdf_claim_id, claim in rows:
            writer.writerow(
                {
                    "pdfClaimId": pdf_claim_id,
                    "aiResponse": orjson.dumps(
                        {"prediction": {"originalExtractedFields": claim}}
                    ).decode("utf-8"),
                    "documentClass": "CMS1500",
                }
            )
