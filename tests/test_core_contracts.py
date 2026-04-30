from __future__ import annotations

from datetime import datetime, timezone

import pytest

from claimbench_core.domain.artifacts import (
    ArtifactRef,
    EvaluationDatasetManifest,
    EvaluationRunManifest,
    SftDatasetManifest,
    SftRunManifest,
)
from claimbench_core.application.ports.core_port import (
    ArtifactStore,
    Clock,
    DatasetRepository,
    IdGenerator,
    ObjectPublisher,
    PromptRepository,
    RunRepository,
)


def test_dataset_manifest_variants_share_base_fields_but_keep_purpose_explicit() -> None:
    base = {
        "dataset_id": "fch-cms1500",
        "dataset_version": "abc123",
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "source_raw_dataset": "data/raw/fch",
        "row_count": 10,
        "media_count": 20,
        "content_digest": "digest",
    }

    eval_manifest = EvaluationDatasetManifest(
        **base,
        samples_artifact=ArtifactRef(uri="dataset.jsonl", media_type="application/jsonl"),
    )
    sft_manifest = SftDatasetManifest(
        **base,
        samples_artifact=ArtifactRef(uri=".", media_type="application/vnd.claimbench.sft-splits"),
        split_metadata={"train": 8, "validation": 2},
    )

    assert eval_manifest.purpose == "benchmark_scoring"
    assert sft_manifest.purpose == "supervised_fine_tuning"
    assert eval_manifest.dataset_id == sft_manifest.dataset_id
    assert sft_manifest.split_metadata["validation"] == 2


def test_run_manifest_variants_capture_different_lifecycles() -> None:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    eval_run = EvaluationRunManifest(
        run_id="bench-1",
        run_name="bench-1",
        created_at=now,
        completed_at=now,
        dataset_manifest="evaluation_dataset_manifest.json",
        model_target="hf://org/model",
        provider="runpod_vllm",
        predictions_artifact=ArtifactRef(uri="predictions.jsonl"),
        metrics_artifact=ArtifactRef(uri="global_metrics.json"),
    )
    sft_run = SftRunManifest(
        run_id="sft-1",
        run_name="sft-1",
        created_at=now,
        completed_at=now,
        dataset_manifest="sft_dataset_manifest.json",
        model_id="unsloth/gemma-4-E4B-it",
        platform="unsloth_vision_trl",
        fine_tune_method="lora",
        output_dir="/workspace/outputs/sft-1",
    )

    assert eval_run.provider == "runpod_vllm"
    assert sft_run.platform == "unsloth_vision_trl"
    assert sft_run.fine_tune_method == "lora"


def test_core_ports_are_nominal_abstract_base_classes() -> None:
    for contract in (
        PromptRepository,
        ArtifactStore,
        DatasetRepository,
        RunRepository,
        ObjectPublisher,
        Clock,
        IdGenerator,
    ):
        with pytest.raises(TypeError):
            contract()
