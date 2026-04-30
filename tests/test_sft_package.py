from __future__ import annotations

import inspect
from pathlib import Path

from claimbench_sft.infrastructure.services.wheelhouse_container_builder import BuildContextPlanner, DockerfileRenderer
from claimbench_sft.application.ports.sft_port import (
    ContainerBuilder,
    ConversationFormatter,
    ExperimentTracker,
    FineTuneStrategy,
    ModelPublisher,
    TrainingPlatform,
)
from claimbench_sft.infrastructure.services.conversation_formatters import GemmaVisionMessagesFormatter, QianfanImagePlaceholderFormatter
from claimbench_sft.infrastructure.services.ms_swift_platform import MsSwiftPlatform
from claimbench_sft.infrastructure.services.unsloth_vision_trl_platform import UnslothVisionTrlPlatform
from claimbench_sft.infrastructure.services.model_publishers import HuggingFaceModelPublisher, NoOpModelPublisher
from claimbench_sft.infrastructure.services.sft_adapter_registry_factory import (
    default_sft_application,
    default_sft_registry,
)
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec
from claimbench_sft.infrastructure.services.fine_tune_strategies import FullFineTuneStrategy, LoraFineTuneStrategy
from claimbench_sft.infrastructure.services.experiment_trackers import NoOpTracker, WandbTracker


def test_sft_recipe_parses_to_typed_spec() -> None:
    spec = SftRunSpec.from_yaml("packages/claimbench-sft/recipes/gemma4_e4b.yaml")

    assert spec.run.name == "gemma4-e4b-fch-cms1500-lora-v1"
    assert spec.dataset.manifest.startswith("hf://")
    assert spec.formatter.name == "gemma_vision_messages"
    assert spec.platform.name == "unsloth_vision_trl"
    assert spec.fine_tune.method == "lora"
    assert spec.container.image.startswith("ghcr.io/")


def test_gemma_and_qianfan_formatters_convert_generic_sft_row() -> None:
    row = {
        "sample_id": "cms-1500_doc1",
        "prompt": "extract",
        "target_json": '{"vendor": null}',
        "images": [],
    }

    gemma = GemmaVisionMessagesFormatter().format_row(row)
    qianfan = QianfanImagePlaceholderFormatter().format_row(row)

    assert gemma["messages"][0]["role"] == "user"
    assert gemma["messages"][1]["content"][0]["text"] == '{"vendor": null}'
    assert qianfan["messages"][0]["content"] == "extract"
    assert qianfan["messages"][1]["content"] == '{"vendor": null}'


def test_sft_dockerfile_uses_wheelhouse_and_never_copies_repo() -> None:
    spec = SftRunSpec.from_yaml("packages/claimbench-sft/recipes/gemma4_e4b.yaml")
    dockerfile = DockerfileRenderer().render(spec)

    assert "COPY wheelhouse/" in dockerfile
    assert "COPY . " not in dockerfile
    assert "git clone" not in dockerfile
    assert "claimbench-sft train" in dockerfile


def test_sft_build_context_contains_dockerfile_and_wheelhouse(tmp_path: Path) -> None:
    spec = SftRunSpec.from_yaml("packages/claimbench-sft/recipes/gemma4_e4b.yaml")
    context = BuildContextPlanner().create_context(spec, tmp_path / "context")

    assert (context / "Dockerfile").is_file()
    assert (context / "wheelhouse").is_dir()
    assert "COPY ." not in (context / "Dockerfile").read_text()


def test_ms_swift_platform_builds_native_command_without_shell_script() -> None:
    spec = SftRunSpec.from_yaml("packages/claimbench-sft/recipes/gemma4_e4b.yaml")
    spec = spec.model_copy(update={"platform": spec.platform.model_copy(update={"name": "ms_swift"})})

    command = MsSwiftPlatform().build_command(spec)

    assert command[:2] == ["swift", "sft"]
    assert "--model" in command
    assert spec.model.id in command


def test_sft_default_adapters_implement_abstract_contracts() -> None:
    assert isinstance(GemmaVisionMessagesFormatter(), ConversationFormatter)
    assert isinstance(QianfanImagePlaceholderFormatter(), ConversationFormatter)
    assert isinstance(LoraFineTuneStrategy(), FineTuneStrategy)
    assert isinstance(FullFineTuneStrategy(), FineTuneStrategy)
    assert isinstance(UnslothVisionTrlPlatform(), TrainingPlatform)
    assert isinstance(MsSwiftPlatform(), TrainingPlatform)
    assert isinstance(WandbTracker(), ExperimentTracker)
    assert isinstance(NoOpTracker(), ExperimentTracker)
    assert isinstance(HuggingFaceModelPublisher(), ModelPublisher)
    assert isinstance(NoOpModelPublisher(), ModelPublisher)
    assert isinstance(BuildContextPlanner(), ContainerBuilder)


def test_sft_registry_resolves_default_adapters_by_name() -> None:
    registry = default_sft_registry()

    assert registry.formatters.get("gemma_vision_messages").name == "gemma_vision_messages"
    assert registry.platforms.get("unsloth_vision_trl").name == "unsloth_vision_trl"
    assert registry.fine_tune_strategies.get("lora").name == "lora"
    assert registry.trackers.get("wandb").name == "wandb"
    assert registry.publishers.get("hf_hub").name == "hf_hub"


def test_sft_application_owns_composition_for_dry_run() -> None:
    spec = SftRunSpec.from_yaml("packages/claimbench-sft/recipes/gemma4_e4b.yaml")
    plan = default_sft_application().dry_run(spec)

    assert plan.platform == "unsloth_vision_trl"
    assert plan.details["trainer_args"]["report_to"] == "wandb"


def test_unsloth_platform_does_not_construct_cross_cutting_adapters() -> None:
    source = inspect.getsource(UnslothVisionTrlPlatform)

    assert "WandbTracker(" not in source
    assert "HuggingFaceModelPublisher(" not in source
    assert "LoraFineTuneStrategy(" not in source


def test_ms_swift_train_executes_through_command_runner() -> None:
    spec = SftRunSpec.from_yaml("packages/claimbench-sft/recipes/gemma4_e4b.yaml")
    spec = spec.model_copy(update={"platform": spec.platform.model_copy(update={"name": "ms_swift"})})
    calls: list[list[str]] = []

    def fake_runner(command: list[str], *, check: bool) -> None:
        calls.append(command)
        assert check is True

    result = MsSwiftPlatform(command_runner=fake_runner).train(
        spec,
        train_dataset=[],
        eval_dataset=[],
        context=default_sft_application()._context_for(spec),
    )

    assert calls and calls[0][:2] == ["swift", "sft"]
    assert result.output_dir == Path(spec.run.output_dir)
