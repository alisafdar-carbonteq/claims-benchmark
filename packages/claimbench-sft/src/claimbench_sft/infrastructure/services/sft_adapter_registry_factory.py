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
    TrainingPlatform,
)
from claimbench_sft.application.services.sft_adapter_registry import SftAdapterRegistry
from claimbench_sft.infrastructure.services.conversation_formatters import (
    GemmaVisionMessagesFormatter,
    QianfanImagePlaceholderFormatter,
)
from claimbench_sft.infrastructure.services.default_dataset_materializer import (
    DatasetMaterializer as DefaultDatasetMaterializer,
)
from claimbench_sft.infrastructure.services.experiment_trackers import NoOpTracker, WandbTracker
from claimbench_sft.infrastructure.services.fine_tune_strategies import (
    FullFineTuneStrategy,
    LoraFineTuneStrategy,
)
from claimbench_sft.infrastructure.services.local_sft_run_manifest_writer import SftRunManifestWriter
from claimbench_sft.infrastructure.services.model_publishers import (
    HuggingFaceModelPublisher,
    NoOpModelPublisher,
)
from claimbench_sft.infrastructure.services.ms_swift_platform import MsSwiftPlatform
from claimbench_sft.infrastructure.services.unsloth_vision_trl_platform import UnslothVisionTrlPlatform
from claimbench_sft.infrastructure.services.wheelhouse_container_builder import BuildContextPlanner


def default_sft_registry() -> SftAdapterRegistry:
    formatters: Registry[ConversationFormatter] = Registry()
    formatters.register(GemmaVisionMessagesFormatter.name, GemmaVisionMessagesFormatter())
    formatters.register(QianfanImagePlaceholderFormatter.name, QianfanImagePlaceholderFormatter())

    materializers: Registry[DatasetMaterializer] = Registry()
    materializers.register(DefaultDatasetMaterializer.name, DefaultDatasetMaterializer())

    fine_tune_strategies: Registry[FineTuneStrategy] = Registry()
    fine_tune_strategies.register(LoraFineTuneStrategy.name, LoraFineTuneStrategy())
    fine_tune_strategies.register(FullFineTuneStrategy.name, FullFineTuneStrategy())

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

    return SftAdapterRegistry(
        formatters=formatters,
        materializers=materializers,
        fine_tune_strategies=fine_tune_strategies,
        platforms=platforms,
        trackers=trackers,
        publishers=publishers,
        container_builders=container_builders,
        manifest_writers=manifest_writers,
    )


def default_sft_application():
    from claimbench_sft.application.workflows.sft_training_workflow import SftTrainingApplication

    return SftTrainingApplication(default_sft_registry())
