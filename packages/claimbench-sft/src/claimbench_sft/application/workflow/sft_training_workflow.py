from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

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

    def load_spec(self, uri: str | Path) -> SftRunSpec:
        return self.registry.spec_sources.get("default").load(uri)

    def compile_spec(self, spec: SftRunSpec, overrides: list[str], output: Path) -> Path:
        payload = spec.model_dump(mode="json")
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Override must use dotted.path=value syntax: {item}")
            key, raw_value = item.split("=", maxsplit=1)
            _apply_override(payload, key, _coerce_override_value(raw_value))
        compiled = SftRunSpec.model_validate(payload)
        return self.registry.spec_writers.get("yaml").write(output, compiled)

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


def _coerce_override_value(value: str) -> Any:
    parsed = yaml.safe_load(value)
    return value if parsed is None and value.strip().lower() != "null" else parsed


def _apply_override(payload: dict[str, Any], dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    if not parts or any(not part for part in parts):
        raise ValueError(f"Invalid override path: {dotted_path}")
    cursor: dict[str, Any] = payload
    for part in parts[:-1]:
        next_value = cursor.setdefault(part, {})
        if not isinstance(next_value, dict):
            raise ValueError(f"Cannot set nested value under non-mapping path: {dotted_path}")
        cursor = next_value
    cursor[parts[-1]] = value
