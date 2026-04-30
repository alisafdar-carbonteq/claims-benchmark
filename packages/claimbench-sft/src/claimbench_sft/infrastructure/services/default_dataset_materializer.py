from __future__ import annotations

from pathlib import Path
import os
from typing import Any

from claimbench_core.utils.jsonl import read_jsonl
from claimbench_sft.application.ports.sft_port import ConversationFormatter
from claimbench_sft.application.ports.sft_port import DatasetMaterializer as DatasetMaterializerContract
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


class FormattedDataset:
    def __init__(self, rows: list[dict[str, Any]], formatter: ConversationFormatter) -> None:
        self.rows = rows
        self.formatter = formatter

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.formatter.format_row(self.rows[index])


class DatasetMaterializer(DatasetMaterializerContract):
    name = "default"

    def load_formatted(self, spec: SftRunSpec, formatter: ConversationFormatter) -> tuple[Any, Any]:
        rows = self.load_rows(spec)
        return (
            FormattedDataset(rows[spec.dataset.train_split], formatter),
            FormattedDataset(rows[spec.dataset.validation_split], formatter),
        )

    def load_rows(self, spec: SftRunSpec) -> dict[str, list[dict[str, Any]]]:
        manifest = spec.dataset.manifest
        if manifest.startswith("hf://"):
            return self._load_hf_dataset(manifest, spec)
        path = Path(manifest)
        root = path.parent if path.name.endswith("manifest.json") else path
        return {
            spec.dataset.train_split: list(read_jsonl(root / f"{spec.dataset.train_split}.jsonl")),
            spec.dataset.validation_split: list(
                read_jsonl(root / f"{spec.dataset.validation_split}.jsonl")
            ),
        }

    def _load_hf_dataset(self, manifest_uri: str, spec: SftRunSpec) -> dict[str, list[dict[str, Any]]]:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install `datasets` to materialize Hugging Face SFT datasets.") from exc

        repo_id = manifest_uri.removeprefix("hf://").split("/", maxsplit=2)
        if len(repo_id) < 2:
            raise ValueError(f"Invalid Hugging Face dataset manifest URI: {manifest_uri}")
        dataset = load_dataset("/".join(repo_id[:2]), token=os.environ.get("HF_TOKEN") or None)
        return {
            spec.dataset.train_split: [dict(row) for row in dataset[spec.dataset.train_split]],
            spec.dataset.validation_split: [
                dict(row) for row in dataset[spec.dataset.validation_split]
            ],
        }
