from __future__ import annotations

from pathlib import Path

from claimbench_sft.application.ports.sft_port import SftExecutionContext, TrainingPlan
from claimbench_sft.application.services.sft_adapter_registry import SftAdapterRegistry
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


class SftTrainingApplication:
    def __init__(self, registry: SftAdapterRegistry) -> None:
        self.registry = registry

    def validate(self, spec: SftRunSpec) -> None:
        platform = self.registry.platforms.get(spec.platform.name)
        context = self._context_for(spec)
        self.registry.formatters.get(spec.formatter.name)
        self.registry.materializers.get("default")
        self.registry.publishers.get(spec.publishing.name)
        platform.validate(spec, context)

    def dry_run(self, spec: SftRunSpec) -> TrainingPlan:
        platform = self.registry.platforms.get(spec.platform.name)
        context = self._context_for(spec)
        self.registry.formatters.get(spec.formatter.name)
        platform.validate(spec, context)
        return platform.dry_run(spec, context)

    def render_dockerfile(self, spec: SftRunSpec) -> str:
        return self.registry.container_builders.get("wheelhouse").render(spec)

    def build_context(
        self,
        spec: SftRunSpec,
        output: Path | str,
        *,
        build_wheels: bool = False,
        extras: list[str] | None = None,
    ) -> Path:
        return self.registry.container_builders.get("wheelhouse").create_context(
            spec,
            output,
            build_wheels=build_wheels,
            extras=extras or [],
        )

    def train(self, spec: SftRunSpec) -> Path:
        formatter = self.registry.formatters.get(spec.formatter.name)
        materializer = self.registry.materializers.get("default")
        platform = self.registry.platforms.get(spec.platform.name)
        publisher = self.registry.publishers.get(spec.publishing.name)
        manifest_writer = self.registry.manifest_writers.get("default")
        context = self._context_for(spec)

        platform.validate(spec, context)
        train_dataset, eval_dataset = materializer.load_formatted(spec, formatter)
        result = platform.train(spec, train_dataset, eval_dataset, context)
        artifacts = publisher.publish(result, spec)
        return manifest_writer.write(spec, artifacts)

    def _context_for(self, spec: SftRunSpec) -> SftExecutionContext:
        return SftExecutionContext(
            fine_tune_strategy=self.registry.fine_tune_strategy_adapter.get(spec.fine_tune.method),
            tracker=self.registry.trackers.get(spec.tracking.name),
        )
