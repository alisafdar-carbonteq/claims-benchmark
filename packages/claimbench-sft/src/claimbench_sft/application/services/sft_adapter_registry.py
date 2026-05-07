from __future__ import annotations

from dataclasses import dataclass

from claimbench_core.application.services.registry_service import Registry
from claimbench_sft.application.ports.sft_port import (
    ContainerBuilder,
    ConversationFormatter,
    DatasetMaterializer,
    ExperimentTracker,
    FineTuneStrategy,
    ModelPublisher,
    SftRunManifestWriter as SftRunManifestWriterContract,
    SftSpecSource,
    SftSpecWriter,
    TrainingPlatform,
)


@dataclass(frozen=True)
class SftAdapterRegistry:
    formatters: Registry[ConversationFormatter]
    materializers: Registry[DatasetMaterializer]
    fine_tune_strategy_adapter: Registry[FineTuneStrategy]
    platforms: Registry[TrainingPlatform]
    trackers: Registry[ExperimentTracker]
    publishers: Registry[ModelPublisher]
    container_builders: Registry[ContainerBuilder]
    manifest_writers: Registry[SftRunManifestWriterContract]
    spec_sources: Registry[SftSpecSource]
    spec_writers: Registry[SftSpecWriter]
