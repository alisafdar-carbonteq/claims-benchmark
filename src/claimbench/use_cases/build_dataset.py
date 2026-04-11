from __future__ import annotations

from pathlib import Path

from claimbench.adapters.dataset.dataset_normalizer import (
    DatasetBuildResult,
    build_normalized_dataset,
)
from claimbench.config.settings import Settings


def build_dataset(
    settings: Settings,
    *,
    overwrite_rendered: bool = False,
    output_path: Path | str | None = None,
) -> DatasetBuildResult:
    dataset_path = Path(output_path or settings.processed_dataset_path)
    rendered_root = Path(settings.data_root) / "processed" / "rendered"
    return build_normalized_dataset(
        settings.raw_data_root,
        dataset_path,
        rendered_root=rendered_root,
        render_dpi=settings.render_dpi,
        overwrite_rendered=overwrite_rendered,
    )
