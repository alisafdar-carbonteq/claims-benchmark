from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from claimbench_data.application.ports.data_port import DatasetPublisher, DocumentRenderer

EvaluationDatasetBuilder = Callable[..., Any]
SftDatasetBuilder = Callable[..., Any]
SampleEvaluationBuilder = Callable[..., list[Any]]


class DataPreparationApplication:
    def __init__(
        self,
        *,
        renderer: DocumentRenderer,
        publisher: DatasetPublisher,
        evaluation_builder: EvaluationDatasetBuilder,
        sft_builder: SftDatasetBuilder,
        sample_evaluation_builder: SampleEvaluationBuilder | None = None,
    ) -> None:
        self.renderer = renderer
        self.publisher = publisher
        self.evaluation_builder = evaluation_builder
        self.sft_builder = sft_builder
        self.sample_evaluation_builder = sample_evaluation_builder

    def build_sample_evaluation_datasets(
        self,
        settings: Any,
        *,
        overwrite_rendered: bool = False,
    ) -> list[Any]:
        if self.sample_evaluation_builder is None:
            raise RuntimeError("Sample evaluation dataset building requires an injected builder.")
        return self.sample_evaluation_builder(
            self,
            settings,
            overwrite_rendered=overwrite_rendered,
        )

    def build_evaluation_dataset(
        self,
        *,
        raw_root: Path | str,
        output: Path | str,
        rendered_root: Path | str | None = None,
        render_dpi: int,
        overwrite_rendered: bool = False,
    ) -> Any:
        output_dir = Path(output)
        return self.evaluation_builder(
            raw_root,
            output_dir / "dataset.jsonl",
            rendered_root=rendered_root or output_dir / "rendered",
            render_dpi=render_dpi,
            overwrite_rendered=overwrite_rendered,
            renderer=self.renderer.render,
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
    ) -> Any:
        return self.sft_builder(
            csv_path=Path(raw_root) / "CMS1500_documents.csv",
            output_root=output,
            render_dpi=render_dpi,
            overwrite_rendered=overwrite_rendered,
            validation_ratio=validation_ratio,
            seed=seed,
            renderer=self.renderer.render,
        )

    def publish_dataset(
        self,
        *,
        manifest: Path | str,
        destination_uri: str,
        private: bool = True,
        max_shard_size: str = "100MB",
    ) -> dict[str, str]:
        return self.publisher.publish(
            manifest=manifest,
            destination_uri=destination_uri,
            private=private,
            max_shard_size=max_shard_size,
        )
