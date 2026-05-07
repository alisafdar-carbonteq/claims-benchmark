from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BuildEvaluationDatasetCommand:
    raw_root: Path
    output: Path
    rendered_root: Path | None
    render_dpi: int
    overwrite_rendered: bool = False


@dataclass(frozen=True)
class BuildEvaluationDatasetResult:
    output_path: Path
    row_count: int
    rendered_image_count: int
    manifest_path: Path | None = None


@dataclass(frozen=True)
class BuildSftDatasetCommand:
    raw_root: Path
    output: Path
    validation_ratio: float
    seed: int
    render_dpi: int
    overwrite_rendered: bool = False


@dataclass(frozen=True)
class BuildSftDatasetResult:
    output_root: Path
    total_rows: int
    train_rows: int
    validation_rows: int
    rendered_image_count: int
    manifest_path: Path
    files: dict[str, Path]


@dataclass(frozen=True)
class PublishDatasetCommand:
    manifest: Path
    destination_uri: str
    private: bool = True
    max_shard_size: str = "100MB"
