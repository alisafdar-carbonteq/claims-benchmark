from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import orjson

from claimbench_data.infra.services import dataset_normalizer_adapter
from claimbench_data.domain.claim_canonicalization import canonicalize_claim_payload
from claimbench_data.domain.sft_dataset_rules import deterministic_split_ids
from claimbench_data.application.ports.data_port import (
    ClaimCanonicalizer,
    DatasetPublisher,
    DatasetWriter,
    DocumentRenderer,
    RawDatasetLocator,
    RawDatasetReader,
    SplitStrategy,
)
from claimbench_data.infra.services.pymupdf_document_renderer_adapter import render_pdf_to_pngs


class LocalRawDatasetLocator(RawDatasetLocator):
    def resolve(self, raw_root: Path | str) -> Path:
        path = Path(raw_root)
        if not path.exists():
            raise FileNotFoundError(f"Raw data root does not exist: {path}")
        return path


class NormalizedBenchmarkDatasetReader(RawDatasetReader):
    def iter_rows(
        self,
        raw_root: Path | str,
        *,
        rendered_root: Path | str,
        render_dpi: int,
        overwrite_rendered: bool = False,
    ) -> Iterable[dict[str, Any]]:
        return dataset_normalizer_adapter.iter_normalized_dataset_rows(
            raw_root,
            rendered_root=rendered_root,
            render_dpi=render_dpi,
            overwrite_rendered=overwrite_rendered,
            renderer=dataset_normalizer_adapter.render_pdf_to_pngs,
        )


class ClaimSchemaCanonicalizer(ClaimCanonicalizer):
    def canonicalize(self, payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        return canonicalize_claim_payload(payload)


class PdfDocumentRenderer(DocumentRenderer):
    def render(
        self,
        pdf_path: Path | str,
        output_dir: Path | str,
        *,
        dpi: int,
        overwrite: bool = False,
    ) -> list[Path]:
        return render_pdf_to_pngs(
            pdf_path,
            output_dir,
            dpi=dpi,
            overwrite=overwrite,
        )


class DeterministicSplitStrategy(SplitStrategy):
    def split(
        self,
        ids: Iterable[str],
        *,
        validation_ratio: float,
        seed: int,
    ) -> tuple[set[str], set[str]]:
        return deterministic_split_ids(
            ids,
            validation_ratio=validation_ratio,
            seed=seed,
        )


class LocalJsonlDatasetWriter(DatasetWriter):
    def write_jsonl(self, path: Path | str, rows: Iterable[dict[str, Any]]) -> int:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        row_count = 0
        with output.open("wb") as file:
            for row in rows:
                file.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
                row_count += 1
        return row_count

    def write_json(self, path: Path | str, value: dict[str, Any]) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2))


class HuggingFaceDatasetPublisher(DatasetPublisher):
    def publish(
        self,
        *,
        manifest: Path | str,
        destination_uri: str,
        private: bool = True,
        max_shard_size: str = "100MB",
    ) -> dict[str, str]:
        if not destination_uri.startswith("hf://"):
            raise ValueError("Only hf:// dataset publishing is implemented.")
        return push_sft_datasets_to_hub(
            output_root=Path(manifest).parent,
            repo_id=destination_uri.removeprefix("hf://"),
            private=private,
            max_shard_size=max_shard_size,
        )


def push_sft_datasets_to_hub(
    *,
    output_root: Path | str,
    repo_id: str | None,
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


def _jsonl_rows_by_split(directory: Path) -> dict[str, list[dict[str, Any]]]:
    from claimbench_core.utils.jsonl import read_jsonl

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
