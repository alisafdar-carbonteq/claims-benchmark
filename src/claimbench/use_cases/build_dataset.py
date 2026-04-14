from __future__ import annotations

from claimbench.adapters.dataset.dataset_normalizer import (
    DatasetBuildResult,
    build_normalized_dataset,
)
from claimbench.config.samples import (
    SAMPLE_NAMES,
    sample_dataset_path,
    sample_raw_root,
    sample_rendered_root,
)
from claimbench.config.settings import Settings


def build_dataset(
    settings: Settings,
    *,
    overwrite_rendered: bool = False,
) -> list[DatasetBuildResult]:
    results: list[DatasetBuildResult] = []
    for sample in SAMPLE_NAMES:
        results.append(
            build_normalized_dataset(
                sample_raw_root(settings.data_root, sample),
                sample_dataset_path(settings.data_root, sample),
                rendered_root=sample_rendered_root(settings.data_root, sample),
                render_dpi=settings.render_dpi,
                overwrite_rendered=overwrite_rendered,
            )
        )
    return results
