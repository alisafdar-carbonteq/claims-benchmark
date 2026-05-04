from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import orjson

from claimbench_data.infra.services import dataset_normalizer_adapter
from claimbench_data.domain.claim_canonicalization import canonicalize_claim_payload
from claimbench_data.application.ports.data_port import (
    ClaimCanonicalizer,
    DatasetPublisher,
    DatasetWriter,
    DocumentRenderer,
    GroundTruthExtractor,
    RawDatasetLocator,
    RawDatasetReader,
    SplitStrategy,
)
from claimbench_data.infra.services.generic_sft_dataset_builder import (
    deterministic_split_ids,
    iter_raw_sft_claim_rows,
    push_sft_datasets_to_hub,
)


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
        )


class GenericSftGroundTruthExtractor(GroundTruthExtractor):
    def iter_claim_rows(self, source: Path | str) -> Iterable[Any]:
        return iter_raw_sft_claim_rows(source)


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
        return dataset_normalizer_adapter.render_pdf_to_pngs(
            pdf_path,
            output_dir,
            dpi=dpi,
            overwrite=overwrite,
        )


class DeterministicSplitStrategy(SplitStrategy):
    def __init__(self, *, validation_ratio: float, seed: int) -> None:
        self.validation_ratio = validation_ratio
        self.seed = seed

    def split(self, ids: Iterable[str]) -> tuple[set[str], set[str]]:
        return deterministic_split_ids(
            ids,
            validation_ratio=self.validation_ratio,
            seed=self.seed,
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
