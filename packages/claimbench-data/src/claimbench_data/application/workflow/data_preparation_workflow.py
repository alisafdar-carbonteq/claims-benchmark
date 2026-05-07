from __future__ import annotations

from pathlib import Path
import hashlib

import orjson

from claimbench_core.application.ports.core_port import Clock, PromptRepository
from claimbench_core.domain.artifacts import ArtifactRef, EvaluationDatasetManifest
from claimbench_data.application.dto.data_command import (
    BuildEvaluationDatasetCommand,
    BuildEvaluationDatasetResult,
    BuildSftDatasetCommand,
    BuildSftDatasetResult,
    PublishDatasetCommand,
)
from claimbench_data.application.ports.data_port import (
    DatasetPublisher,
    DatasetWriter,
    DocumentRenderer,
    GroundTruthExtractor,
    RawDatasetLocator,
    RawDatasetReader,
    SplitStrategy,
)
from claimbench_data.domain.sft_dataset_rules import build_sft_manifest, generic_sft_row


class BuildEvaluationDatasetWorkflow:
    def __init__(
        self,
        *,
        locator: RawDatasetLocator,
        reader: RawDatasetReader,
        writer: DatasetWriter,
        clock: Clock,
    ) -> None:
        self.locator = locator
        self.reader = reader
        self.writer = writer
        self.clock = clock

    def run(self, command: BuildEvaluationDatasetCommand) -> BuildEvaluationDatasetResult:
        raw_root = self.locator.resolve(command.raw_root)
        output_path = command.output / "dataset.jsonl"
        rendered_root = command.rendered_root or command.output / "rendered"
        rows = list(
            self.reader.iter_rows(
                raw_root,
                rendered_root=rendered_root,
                render_dpi=command.render_dpi,
                overwrite_rendered=command.overwrite_rendered,
            )
        )
        self.writer.write_jsonl(output_path, rows)
        content_digest = _rows_digest(rows)
        rendered_image_count = sum(len(row.get("image_paths") or []) for row in rows)
        manifest_path = command.output / "evaluation_dataset_manifest.json"
        manifest = EvaluationDatasetManifest(
            dataset_id=command.output.name,
            dataset_version=content_digest[:12],
            created_at=self.clock.now(),
            source_raw_dataset=raw_root.as_posix(),
            row_count=len(rows),
            media_count=rendered_image_count,
            content_digest=content_digest,
            artifacts=[
                ArtifactRef(
                    uri=output_path.name,
                    media_type="application/jsonl",
                    row_count=len(rows),
                )
            ],
            samples_artifact=ArtifactRef(
                uri=output_path.name,
                media_type="application/jsonl",
                row_count=len(rows),
            ),
            rendered_media_artifact=ArtifactRef(
                uri=Path(rendered_root).as_posix(),
                media_type="inode/directory",
            ),
        )
        self.writer.write_json(manifest_path, manifest.model_dump(mode="json"))
        return BuildEvaluationDatasetResult(
            output_path=output_path,
            row_count=len(rows),
            rendered_image_count=rendered_image_count,
            manifest_path=manifest_path,
        )


class BuildSftDatasetWorkflow:
    def __init__(
        self,
        *,
        locator: RawDatasetLocator,
        extractor: GroundTruthExtractor,
        renderer: DocumentRenderer,
        split_strategy: SplitStrategy,
        writer: DatasetWriter,
        prompt_repository: PromptRepository,
        clock: Clock,
    ) -> None:
        self.locator = locator
        self.extractor = extractor
        self.renderer = renderer
        self.split_strategy = split_strategy
        self.writer = writer
        self.prompt_repository = prompt_repository
        self.clock = clock

    def run(self, command: BuildSftDatasetCommand) -> BuildSftDatasetResult:
        raw_root = self.locator.resolve(command.raw_root)
        csv_path = raw_root / "CMS1500_documents.csv"
        output = command.output
        rendered_root = output / "rendered"
        prompt = self.prompt_repository.load_prompt("cms-1500")
        source_rows = list(self.extractor.iter_claim_rows(csv_path))
        train_ids, validation_ids = self.split_strategy.split(
            [row.pdf_claim_id for row in source_rows],
            validation_ratio=command.validation_ratio,
            seed=command.seed,
        )

        rows_by_split: dict[str, list[dict]] = {"train": [], "validation": []}
        rendered_image_count = 0
        for row in source_rows:
            split = "validation" if row.pdf_claim_id in validation_ids else "train"
            if row.pdf_claim_id not in train_ids and row.pdf_claim_id not in validation_ids:
                raise ValueError(f"Internal split error for {row.pdf_claim_id}")
            image_paths = self.renderer.render(
                row.pdf_path,
                rendered_root / row.pdf_claim_id,
                dpi=command.render_dpi,
                overwrite=command.overwrite_rendered,
            )
            rendered_image_count += len(image_paths)
            rows_by_split[split].append(generic_sft_row(row, image_paths, prompt, split=split))

        files = {split: output / f"{split}.jsonl" for split in rows_by_split}
        for split, path in files.items():
            self.writer.write_jsonl(path, rows_by_split[split])

        manifest = build_sft_manifest(
            output=output,
            csv_path=csv_path,
            rows_by_split=rows_by_split,
            rendered_image_count=rendered_image_count,
            seed=command.seed,
            validation_ratio=command.validation_ratio,
            created_at=self.clock.now(),
        )
        manifest_path = output / "sft_dataset_manifest.json"
        self.writer.write_json(manifest_path, manifest.model_dump(mode="json"))
        files["manifest"] = manifest_path
        return BuildSftDatasetResult(
            output_root=output,
            total_rows=len(source_rows),
            train_rows=len(rows_by_split["train"]),
            validation_rows=len(rows_by_split["validation"]),
            rendered_image_count=rendered_image_count,
            manifest_path=manifest_path,
            files=files,
        )


class PublishDatasetWorkflow:
    def __init__(self, *, publisher: DatasetPublisher) -> None:
        self.publisher = publisher

    def run(self, command: PublishDatasetCommand) -> dict[str, str]:
        return self.publisher.publish(
            manifest=command.manifest,
            destination_uri=command.destination_uri,
            private=command.private,
            max_shard_size=command.max_shard_size,
        )


class DataPreparationApplication:
    def __init__(
        self,
        *,
        build_evaluation_workflow: BuildEvaluationDatasetWorkflow,
        build_sft_workflow: BuildSftDatasetWorkflow,
        publish_workflow: PublishDatasetWorkflow,
    ) -> None:
        self.build_evaluation_workflow = build_evaluation_workflow
        self.build_sft_workflow = build_sft_workflow
        self.publish_workflow = publish_workflow

    def build_evaluation_dataset(
        self,
        *,
        raw_root: Path | str,
        output: Path | str,
        rendered_root: Path | str | None = None,
        render_dpi: int,
        overwrite_rendered: bool = False,
    ) -> BuildEvaluationDatasetResult:
        return self.build_evaluation_workflow.run(
            BuildEvaluationDatasetCommand(
                raw_root=Path(raw_root),
                output=Path(output),
                rendered_root=Path(rendered_root) if rendered_root is not None else None,
                render_dpi=render_dpi,
                overwrite_rendered=overwrite_rendered,
            )
        )

    def build_sft_dataset(
        self,
        *,
        raw_root: Path | str,
        output: Path | str,
        validation_ratio: float,
        seed: int,
        render_dpi: int,
        overwrite_rendered: bool = False,
    ) -> BuildSftDatasetResult:
        return self.build_sft_workflow.run(
            BuildSftDatasetCommand(
                raw_root=Path(raw_root),
                output=Path(output),
                validation_ratio=validation_ratio,
                seed=seed,
                render_dpi=render_dpi,
                overwrite_rendered=overwrite_rendered,
            )
        )

    def publish_dataset(
        self,
        *,
        manifest: Path | str,
        destination_uri: str,
        private: bool = True,
        max_shard_size: str = "100MB",
    ) -> dict[str, str]:
        return self.publish_workflow.run(
            PublishDatasetCommand(
                manifest=Path(manifest),
                destination_uri=destination_uri,
                private=private,
                max_shard_size=max_shard_size,
            )
        )


def _rows_digest(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(orjson.dumps(row, option=orjson.OPT_SORT_KEYS))
        digest.update(b"\n")
    return digest.hexdigest()
