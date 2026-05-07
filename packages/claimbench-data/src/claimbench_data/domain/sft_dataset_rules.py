from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import ceil
from pathlib import Path
import hashlib
from typing import Any

import orjson

from claimbench_core.domain.artifacts import ArtifactRef, SftDatasetManifest


DEFAULT_SPLIT_SEED = 3407
DEFAULT_VALIDATION_RATIO = 0.2


@dataclass(frozen=True)
class RawSftClaimRow:
    pdf_claim_id: str
    document_class: str | None
    ground_truth: dict[str, Any]
    canonicalization_warnings: list[str]
    csv_path: Path
    csv_row_number: int
    pdf_path: Path


def unwrap_ai_response_claim_payload(payload: dict[str, Any]) -> dict[str, Any]:
    prediction = payload.get("prediction")
    if isinstance(prediction, dict):
        extracted = prediction.get("originalExtractedFields")
        if isinstance(extracted, dict):
            return extracted
    if _looks_like_claim_payload(payload):
        return payload
    raise ValueError(
        "Expected aiResponse to be a Claim object or to contain "
        "prediction.originalExtractedFields"
    )


def deterministic_split_ids(
    pdf_claim_ids: Iterable[str],
    *,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
    seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[set[str], set[str]]:
    ids = sorted(set(pdf_claim_ids))
    if not ids:
        return set(), set()
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")

    validation_count = ceil(len(ids) * validation_ratio)
    if len(ids) > 1:
        validation_count = min(max(validation_count, 1), len(ids) - 1)

    ranked = sorted(ids, key=lambda value: _split_key(value, seed))
    validation_ids = set(ranked[:validation_count])
    train_ids = set(ranked[validation_count:])
    return train_ids, validation_ids


def generic_sft_row(
    row: RawSftClaimRow,
    image_paths: Iterable[Path],
    prompt: str,
    *,
    split: str,
) -> dict[str, Any]:
    image_values = [path.resolve().as_posix() for path in image_paths]
    return {
        "sample_id": f"cms-1500_{row.pdf_claim_id}",
        "pdfClaimId": row.pdf_claim_id,
        "split": split,
        "prompt_id": "cms-1500",
        "prompt": prompt,
        "target_json": orjson.dumps(row.ground_truth).decode("utf-8"),
        "images": image_values,
        "metadata": {
            "source": "fch_cms1500",
            "document_class": row.document_class,
            "csv_path": row.csv_path.as_posix(),
            "csv_row_number": row.csv_row_number,
            "canonicalization_warnings": row.canonicalization_warnings,
        },
    }


def build_sft_manifest(
    *,
    output: Path,
    csv_path: Path,
    rows_by_split: dict[str, list[dict[str, Any]]],
    rendered_image_count: int,
    seed: int,
    validation_ratio: float,
    created_at: datetime,
) -> SftDatasetManifest:
    all_rows = [row for rows in rows_by_split.values() for row in rows]
    content_digest = rows_digest(all_rows)
    return SftDatasetManifest(
        dataset_id=output.name,
        dataset_version=content_digest[:12],
        created_at=created_at,
        source_raw_dataset=csv_path.parent.as_posix(),
        row_count=len(all_rows),
        media_count=rendered_image_count,
        prompt_catalog_version="1.0",
        content_digest=content_digest,
        artifacts=[
            ArtifactRef(uri="train.jsonl", media_type="application/jsonl", row_count=len(rows_by_split["train"])),
            ArtifactRef(
                uri="validation.jsonl",
                media_type="application/jsonl",
                row_count=len(rows_by_split["validation"]),
            ),
        ],
        samples_artifact=ArtifactRef(uri=".", media_type="application/vnd.claimbench.sft-splits"),
        rendered_media_artifact=ArtifactRef(uri="rendered", media_type="inode/directory"),
        split_metadata={
            "train": len(rows_by_split["train"]),
            "validation": len(rows_by_split["validation"]),
            "validation_ratio": validation_ratio,
            "seed": seed,
        },
    )


def rows_digest(rows: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda value: str(value.get("sample_id", ""))):
        digest.update(orjson.dumps(row, option=orjson.OPT_SORT_KEYS))
        digest.update(b"\n")
    return digest.hexdigest()


def _looks_like_claim_payload(payload: dict[str, Any]) -> bool:
    return "patients" in payload and "prediction" not in payload


def _split_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()
