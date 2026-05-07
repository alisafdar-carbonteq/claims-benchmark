from __future__ import annotations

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
from claimbench_sft.application.services.sft_adapter_registry import SftAdapterRegistry
from claimbench_sft.infra.services.conversation_formatter_adapter import (
    GemmaVisionMessagesFormatter,
    QianfanImagePlaceholderFormatter,
)
from claimbench_sft.infra.services.dataset_materializer_adapter import (
    DatasetMaterializer as DefaultDatasetMaterializer,
)
from claimbench_sft.infra.services.experiment_tracker_adapter import NoOpTracker, WandbTracker
from claimbench_sft.infra.services.fine_tune_strategy_adapter import (
    FullFineTuneStrategy,
    LoraFineTuneStrategy,
)
from claimbench_sft.infra.services.local_sft_run_manifest_writer_adapter import SftRunManifestWriter
from claimbench_sft.infra.services.model_publisher_adapter import (
    HuggingFaceModelPublisher,
    NoOpModelPublisher,
)
from claimbench_sft.infra.services.ms_swift_platform_adapter import MsSwiftPlatform
from claimbench_sft.infra.services.unsloth_vision_trl_platform_adapter import UnslothVisionTrlPlatform
from claimbench_sft.infra.services.wheelhouse_container_builder_adapter import BuildContextPlanner
from claimbench_sft.infra.services.sft_spec_io_adapter import DefaultSftSpecSource, YamlSftSpecWriter


def default_sft_registry() -> SftAdapterRegistry:
    formatters: Registry[ConversationFormatter] = Registry()
    formatters.register(GemmaVisionMessagesFormatter.name, GemmaVisionMessagesFormatter())
    formatters.register(QianfanImagePlaceholderFormatter.name, QianfanImagePlaceholderFormatter())

    materializers: Registry[DatasetMaterializer] = Registry()
    materializers.register(DefaultDatasetMaterializer.name, DefaultDatasetMaterializer())

    fine_tune_strategy_adapter: Registry[FineTuneStrategy] = Registry()
    fine_tune_strategy_adapter.register(LoraFineTuneStrategy.name, LoraFineTuneStrategy())
    fine_tune_strategy_adapter.register(FullFineTuneStrategy.name, FullFineTuneStrategy())

    platforms: Registry[TrainingPlatform] = Registry()
    platforms.register(UnslothVisionTrlPlatform.name, UnslothVisionTrlPlatform())
    platforms.register(MsSwiftPlatform.name, MsSwiftPlatform())

    trackers: Registry[ExperimentTracker] = Registry()
    trackers.register(WandbTracker.name, WandbTracker())
    trackers.register(NoOpTracker.name, NoOpTracker())

    publishers: Registry[ModelPublisher] = Registry()
    publishers.register(HuggingFaceModelPublisher.name, HuggingFaceModelPublisher())
    publishers.register(NoOpModelPublisher.name, NoOpModelPublisher())

    container_builders: Registry[ContainerBuilder] = Registry()
    container_builders.register(BuildContextPlanner.name, BuildContextPlanner())

    manifest_writers: Registry[SftRunManifestWriterContract] = Registry()
    manifest_writers.register(SftRunManifestWriter.name, SftRunManifestWriter())

    spec_sources: Registry[SftSpecSource] = Registry()
    spec_sources.register(DefaultSftSpecSource.name, DefaultSftSpecSource())

    spec_writers: Registry[SftSpecWriter] = Registry()
    spec_writers.register(YamlSftSpecWriter.name, YamlSftSpecWriter())

    return SftAdapterRegistry(
        formatters=formatters,
        materializers=materializers,
        fine_tune_strategy_adapter=fine_tune_strategy_adapter,
        platforms=platforms,
        trackers=trackers,
        publishers=publishers,
        container_builders=container_builders,
        manifest_writers=manifest_writers,
        spec_sources=spec_sources,
        spec_writers=spec_writers,
    )


def default_sft_application():
    from claimbench_sft.application.workflow.sft_training_workflow import SftTrainingApplication

    return SftTrainingApplication(default_sft_registry())
