from __future__ import annotations

import csv
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
import hashlib
from typing import Any

import orjson
from pydantic import ValidationError

from claimbench_data.domain.claim_canonicalization import canonicalize_claim_payload
from claimbench_data.infra.services.pymupdf_document_renderer_adapter import render_pdf_to_pngs
from claimbench_core.domain.artifacts import ArtifactRef, SftDatasetManifest
from claimbench_core.infra.services.yaml_prompt_repository_adapter import PromptBuilder
from claimbench_core.domain.claim_schema import Claim
from claimbench_core.utils.jsonl import read_jsonl, write_jsonl


DEFAULT_SFT_RAW_ROOT = Path("data/raw/FCH-Dataset/Total-Predicted-Claims/CMS-1500")
DEFAULT_SFT_CSV = DEFAULT_SFT_RAW_ROOT / "CMS1500_documents.csv"
DEFAULT_SFT_OUTPUT_ROOT = Path("data/sft/fch-cms1500")
DEFAULT_SPLIT_SEED = 3407
DEFAULT_VALIDATION_RATIO = 0.2
DEFAULT_RENDER_DPI = 300


@dataclass(frozen=True)
class RawSftClaimRow:
    pdf_claim_id: str
    document_class: str | None
    ground_truth: dict[str, Any]
    canonicalization_warnings: list[str]
    csv_path: Path
    csv_row_number: int
    pdf_path: Path


@dataclass(frozen=True)
class SftDatasetBuildResult:
    output_root: Path
    total_rows: int
    train_rows: int
    validation_rows: int
    rendered_image_count: int
    manifest_path: Path
    files: dict[str, Path]


def unwrap_ai_response_claim_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the claim payload from FCH CSV rows.

    FCH stores pseudo-labels under prediction.originalExtractedFields. Existing
    curated samples store the claim object directly, so this also accepts direct
    claim payloads to keep tests and one-off data repair workflows simple.
    """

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


def iter_raw_sft_claim_rows(csv_path: Path | str = DEFAULT_SFT_CSV) -> Iterable[RawSftClaimRow]:
    path = Path(csv_path)
    pdf_dir = path.parent
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing_columns = {"pdfClaimId", "aiResponse"} - set(reader.fieldnames or [])
        if missing_columns:
            names = ", ".join(sorted(missing_columns))
            raise ValueError(f"{path} is missing required column(s): {names}")

        for row_number, row in enumerate(reader, start=2):
            pdf_claim_id = (row.get("pdfClaimId") or "").strip()
            if not pdf_claim_id:
                raise ValueError(f"{path}:{row_number} has an empty pdfClaimId")

            pdf_path = pdf_dir / f"{pdf_claim_id}.pdf"
            if not pdf_path.exists():
                raise FileNotFoundError(f"Missing PDF for {path}:{row_number}: {pdf_path}")

            try:
                raw_payload = orjson.loads(row.get("aiResponse") or "")
            except orjson.JSONDecodeError as exc:
                raise ValueError(f"{path}:{row_number} has invalid aiResponse JSON: {exc}") from exc
            if not isinstance(raw_payload, dict):
                raise ValueError(f"{path}:{row_number} aiResponse must be a JSON object")

            claim_payload = unwrap_ai_response_claim_payload(raw_payload)
            canonical_payload, warnings = canonicalize_claim_payload(claim_payload)
            try:
                claim = Claim.model_validate(canonical_payload)
            except ValidationError as exc:
                raise ValueError(f"{path}:{row_number} ground truth does not match Claim: {exc}") from exc

            ground_truth = claim.model_dump(mode="json")

            yield RawSftClaimRow(
                pdf_claim_id=pdf_claim_id,
                document_class=(row.get("documentClass") or "").strip() or None,
                ground_truth=ground_truth,
                canonicalization_warnings=warnings,
                csv_path=path,
                csv_row_number=row_number,
                pdf_path=pdf_path,
            )


def build_generic_sft_dataset(
    *,
    csv_path: Path | str = DEFAULT_SFT_CSV,
    output_root: Path | str = DEFAULT_SFT_OUTPUT_ROOT,
    render_dpi: int = DEFAULT_RENDER_DPI,
    overwrite_rendered: bool = False,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
    seed: int = DEFAULT_SPLIT_SEED,
    prompt: str | None = None,
    renderer: Callable[..., list[Path]] = render_pdf_to_pngs,
) -> SftDatasetBuildResult:
    output = Path(output_root)
    rendered_root = output / "rendered"
    prompt_text = prompt if prompt is not None else PromptBuilder().build_prompt("cms-1500")

    rows = list(iter_raw_sft_claim_rows(csv_path))
    train_ids, validation_ids = deterministic_split_ids(
        [row.pdf_claim_id for row in rows],
        validation_ratio=validation_ratio,
        seed=seed,
    )

    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    rendered_image_count = 0

    for row in rows:
        split = "validation" if row.pdf_claim_id in validation_ids else "train"
        if row.pdf_claim_id not in train_ids and row.pdf_claim_id not in validation_ids:
            raise ValueError(f"Internal split error for {row.pdf_claim_id}")

        image_dir = rendered_root / row.pdf_claim_id
        image_paths = renderer(
            row.pdf_path,
            image_dir,
            dpi=render_dpi,
            overwrite=overwrite_rendered,
        )
        rendered_image_count += len(image_paths)

        rows_by_split[split].append(_generic_sft_row(row, image_paths, prompt_text, split=split))

    files = _write_outputs(
        output,
        rows_by_split=rows_by_split,
    )
    manifest_path = output / "sft_dataset_manifest.json"
    manifest = _build_manifest(
        output=output,
        csv_path=Path(csv_path),
        rows_by_split=rows_by_split,
        rendered_image_count=rendered_image_count,
        seed=seed,
        validation_ratio=validation_ratio,
    )
    manifest_path.write_bytes(orjson.dumps(manifest.model_dump(mode="json"), option=orjson.OPT_INDENT_2))
    files["manifest"] = manifest_path
    return SftDatasetBuildResult(
        output_root=output,
        total_rows=len(rows),
        train_rows=len(rows_by_split["train"]),
        validation_rows=len(rows_by_split["validation"]),
        rendered_image_count=rendered_image_count,
        manifest_path=manifest_path,
        files=files,
    )


def push_sft_datasets_to_hub(
    *,
    output_root: Path | str = DEFAULT_SFT_OUTPUT_ROOT,
    repo_id: str | None = None,
    private: bool = True,
    max_shard_size: str = "100MB",
) -> dict[str, str]:
    try:
        from datasets import Dataset, DatasetDict, Image
    except ImportError as exc:
        raise RuntimeError(
            "Install `datasets` to push SFT datasets to Hugging Face Hub."
        ) from exc

    output = Path(output_root)
    pushed: dict[str, str] = {}

    if not repo_id:
        return pushed

    rows_by_split = _jsonl_rows_by_split(output)
    max_images = _max_image_count(rows_by_split.values())
    image_columns = _hub_image_columns(max_images)
    dataset = DatasetDict()
    for split, rows in rows_by_split.items():
        split_dataset = Dataset.from_list([_hub_upload_row(row, image_columns) for row in rows])
        for column in image_columns:
            split_dataset = split_dataset.cast_column(column, Image())
        dataset[split] = split_dataset
    dataset.push_to_hub(repo_id, private=private, max_shard_size=max_shard_size)
    pushed["generic"] = repo_id

    return pushed


def _dataset_dict_from_jsonl(directory: Path) -> Any:
    try:
        from datasets import Dataset, DatasetDict
    except ImportError as exc:
        raise RuntimeError("Install `datasets` to load generated SFT JSONL files.") from exc

    return DatasetDict(
        {
            "train": Dataset.from_list(list(read_jsonl(directory / "train.jsonl"))),
            "validation": Dataset.from_list(list(read_jsonl(directory / "validation.jsonl"))),
        }
    )


def _jsonl_rows_by_split(directory: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        "train": list(read_jsonl(directory / "train.jsonl")),
        "validation": list(read_jsonl(directory / "validation.jsonl")),
    }


def _max_image_count(split_rows: Iterable[list[dict[str, Any]]]) -> int:
    return max(
        (len(row.get("images") or []) for rows in split_rows for row in rows),
        default=0,
    )


def _hub_image_columns(max_images: int) -> list[str]:
    return [f"image_{index:03d}" for index in range(1, max_images + 1)]


def _hub_upload_row(row: dict[str, Any], image_columns: list[str]) -> dict[str, Any]:
    """Return a Hub-portable row with flat Image columns.

    `datasets` can embed top-level `Image()` columns reliably. Embedding
    `Sequence(Image())` currently fails for this dataset with a PyArrow
    ChunkedArray error, so we store pages as image_001, image_002, ... and let
    training/materialization code reconstruct the original `images` list.
    """

    image_values = list(row.get("images") or [])
    image_refs = image_columns[: len(image_values)]
    hub_row = dict(row)
    hub_row["image_count"] = len(image_values)
    hub_row["images"] = image_refs
    hub_row["messages"] = _replace_message_image_values(row.get("messages"), image_refs)
    for column, image_value in zip(image_columns, image_values, strict=False):
        hub_row[column] = image_value
    for column in image_columns[len(image_values) :]:
        hub_row[column] = None
    return hub_row


def _replace_message_image_values(messages: Any, image_refs: list[str]) -> Any:
    if not isinstance(messages, list):
        return messages

    next_image = 0
    rewritten_messages = []
    for message in messages:
        if not isinstance(message, dict):
            rewritten_messages.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, list):
            rewritten_messages.append(message)
            continue

        rewritten_content = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                image_ref = image_refs[next_image] if next_image < len(image_refs) else None
                rewritten_content.append({**part, "image": image_ref})
                next_image += 1
            else:
                rewritten_content.append(part)
        rewritten_messages.append({**message, "content": rewritten_content})
    return rewritten_messages


def _generic_sft_row(
    row: RawSftClaimRow,
    image_paths: Iterable[Path],
    prompt: str,
    *,
    split: str,
) -> dict[str, Any]:
    image_values = [path.resolve().as_posix() for path in image_paths]
    target_json = _json_target(row.ground_truth)
    return {
        "sample_id": f"cms-1500_{row.pdf_claim_id}",
        "pdfClaimId": row.pdf_claim_id,
        "split": split,
        "prompt_id": "cms-1500",
        "prompt": prompt,
        "target_json": target_json,
        "images": image_values,
        "metadata": {
            "source": "fch_cms1500",
            "document_class": row.document_class,
            "csv_path": row.csv_path.as_posix(),
            "csv_row_number": row.csv_row_number,
            "canonicalization_warnings": row.canonicalization_warnings,
        },
    }


def _write_outputs(
    output: Path,
    *,
    rows_by_split: dict[str, list[dict[str, Any]]],
) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for split, rows in rows_by_split.items():
        path = output / f"{split}.jsonl"
        write_jsonl(path, rows)
        files[split] = path

    return files


def _build_manifest(
    *,
    output: Path,
    csv_path: Path,
    rows_by_split: dict[str, list[dict[str, Any]]],
    rendered_image_count: int,
    seed: int,
    validation_ratio: float,
) -> SftDatasetManifest:
    all_rows = [row for rows in rows_by_split.values() for row in rows]
    content_digest = _rows_digest(all_rows)
    return SftDatasetManifest(
        dataset_id=output.name,
        dataset_version=content_digest[:12],
        created_at=datetime.now(timezone.utc),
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


def _rows_digest(rows: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda value: str(value.get("sample_id", ""))):
        digest.update(orjson.dumps(row, option=orjson.OPT_SORT_KEYS))
        digest.update(b"\n")
    return digest.hexdigest()


def _json_target(payload: dict[str, Any]) -> str:
    return orjson.dumps(payload).decode("utf-8")


def _looks_like_claim_payload(payload: dict[str, Any]) -> bool:
    return "patients" in payload and "prediction" not in payload


def _split_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()
