from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ArtifactRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uri: str
    media_type: str = "application/octet-stream"
    digest: str | None = None
    row_count: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MediaRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uri: str
    media_type: str = "image/png"
    page_number: int | None = None
    digest: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkSample(BaseModel):
    model_config = ConfigDict(extra="allow")

    sample_id: str
    category: str
    prompt_category: str | None = None
    image_paths: list[str] = Field(default_factory=list)
    ground_truth: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenericSftSample(BaseModel):
    model_config = ConfigDict(extra="allow")

    sample_id: str
    split: str
    prompt_id: str
    prompt: str
    target_json: str
    images: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetManifestBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_version: str
    created_at: datetime
    source_raw_dataset: str
    row_count: int
    media_count: int
    schema_version: str = "1.0"
    prompt_catalog_version: str = "1.0"
    content_digest: str
    artifacts: list[ArtifactRef] = Field(default_factory=list)


class EvaluationDatasetManifest(DatasetManifestBase):
    purpose: Literal["benchmark_scoring"] = "benchmark_scoring"
    samples_artifact: ArtifactRef
    rendered_media_artifact: ArtifactRef | None = None
    ground_truth_schema: str = "claim.v1"


class SftDatasetManifest(DatasetManifestBase):
    purpose: Literal["supervised_fine_tuning"] = "supervised_fine_tuning"
    samples_artifact: ArtifactRef
    rendered_media_artifact: ArtifactRef | None = None
    split_metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationRunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    run_name: str
    created_at: datetime
    completed_at: datetime | None = None
    dataset_manifest: str | None
    model_target: str
    provider: str
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    predictions_artifact: ArtifactRef
    metrics_artifact: ArtifactRef
    latency_artifact: ArtifactRef | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SftRunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    run_name: str
    created_at: datetime
    completed_at: datetime | None = None
    dataset_manifest: str
    recipe_digest: str | None = None
    model_id: str
    platform: str
    fine_tune_method: Literal["lora", "full"]
    container_image: str | None = None
    tracking_uri: str | None = None
    model_artifacts: list[ArtifactRef] = Field(default_factory=list)
    output_dir: str
    metadata: dict[str, Any] = Field(default_factory=dict)

