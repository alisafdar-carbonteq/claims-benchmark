from __future__ import annotations

from pathlib import Path
from typing import Any

from claimbench_core.domain.samples import (
    SAMPLE_NAMES,
    sample_dataset_path,
    sample_raw_root,
    sample_rendered_root,
)
from claimbench_core.infra.config.settings import Settings
from claimbench_data.application.workflow.data_preparation_workflow import DataPreparationApplication
from claimbench_data.infra.services.data_services_adapter import (
    HuggingFaceDatasetPublisher,
    PdfDocumentRenderer,
)
from claimbench_data.infra.services.dataset_normalizer_adapter import (
    build_normalized_dataset,
)
from claimbench_data.infra.services.generic_sft_dataset_builder import (
    build_generic_sft_dataset,
)


def default_data_application() -> DataPreparationApplication:
    return DataPreparationApplication(
        renderer=PdfDocumentRenderer(),
        publisher=HuggingFaceDatasetPublisher(),
        evaluation_builder=build_normalized_dataset,
        sft_builder=build_generic_sft_dataset,
        sample_evaluation_builder=build_sample_evaluation_datasets,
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
    from claimbench_data.infra.services.generic_sft_dataset_builder import DEFAULT_SFT_CSV

    return DEFAULT_SFT_CSV.parent
