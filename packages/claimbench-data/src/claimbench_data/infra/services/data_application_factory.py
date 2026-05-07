from __future__ import annotations

from pathlib import Path
from typing import Any

from claimbench_core.domain.samples import (
    SAMPLE_NAMES,
    sample_dataset_path,
    sample_raw_root,
    sample_rendered_root,
)
from claimbench_core.infra.services.runtime_adapter import SystemClock
from claimbench_core.infra.services.yaml_prompt_repository_adapter import YamlPromptRepository
from claimbench_core.infra.config.settings import Settings
from claimbench_data.application.workflow.data_preparation_workflow import (
    BuildEvaluationDatasetWorkflow,
    BuildSftDatasetWorkflow,
    DataPreparationApplication,
    PublishDatasetWorkflow,
)
from claimbench_data.infra.services.data_services_adapter import (
    DeterministicSplitStrategy,
    HuggingFaceDatasetPublisher,
    LocalJsonlDatasetWriter,
    LocalRawDatasetLocator,
    NormalizedBenchmarkDatasetReader,
    PdfDocumentRenderer,
)
from claimbench_data.infra.services.sft_ground_truth_extractor_adapter import GenericSftGroundTruthExtractor


def default_data_application() -> DataPreparationApplication:
    locator = LocalRawDatasetLocator()
    renderer = PdfDocumentRenderer()
    writer = LocalJsonlDatasetWriter()
    clock = SystemClock()
    return DataPreparationApplication(
        build_evaluation_workflow=BuildEvaluationDatasetWorkflow(
            locator=locator,
            reader=NormalizedBenchmarkDatasetReader(),
            writer=writer,
            clock=clock,
        ),
        build_sft_workflow=BuildSftDatasetWorkflow(
            locator=locator,
            extractor=GenericSftGroundTruthExtractor(),
            renderer=renderer,
            split_strategy=DeterministicSplitStrategy(),
            writer=writer,
            prompt_repository=YamlPromptRepository(),
            clock=clock,
        ),
        publish_workflow=PublishDatasetWorkflow(
            publisher=HuggingFaceDatasetPublisher(),
        ),
    )


def build_sample_evaluation_datasets(
    application: DataPreparationApplication,
    settings: Settings,
    *,
    overwrite_rendered: bool = False,
) -> list[Any]:
    results: list[Any] = []
    for sample in SAMPLE_NAMES:
        results.append(
            application.build_evaluation_dataset(
                raw_root=sample_raw_root(settings.data_root, sample),
                output=sample_dataset_path(settings.data_root, sample).parent,
                rendered_root=sample_rendered_root(settings.data_root, sample),
                render_dpi=settings.render_dpi,
                overwrite_rendered=overwrite_rendered,
            )
        )
    return results


def default_sft_raw_root() -> Path:
    return Path("data/raw/FCH-Dataset/Total-Predicted-Claims/CMS-1500")
