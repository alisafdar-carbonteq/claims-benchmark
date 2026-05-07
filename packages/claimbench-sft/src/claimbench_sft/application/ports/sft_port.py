from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


class NamedAdapter(ABC):
    name: str


class ConversationFormatter(NamedAdapter):
    @abstractmethod
    def format_row(self, row: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class DatasetMaterializer(NamedAdapter):
    @abstractmethod
    def load_formatted(
        self,
        spec: SftRunSpec,
        formatter: ConversationFormatter,
    ) -> tuple[Any, Any]:
        raise NotImplementedError


class FineTuneStrategy(NamedAdapter):
    @abstractmethod
    def unsloth_kwargs(self, spec: SftRunSpec) -> dict[str, Any]:
        raise NotImplementedError


class ExperimentTracker(NamedAdapter):
    @abstractmethod
    def report_to(self, spec: SftRunSpec) -> str:
        raise NotImplementedError


class ModelPublisher(NamedAdapter):
    @abstractmethod
    def publish(self, result: TrainingResult, spec: SftRunSpec) -> list[str]:
        raise NotImplementedError


class TrainingPlatform(NamedAdapter):
    @abstractmethod
    def config_model(self) -> type[BaseModel] | None:
        raise NotImplementedError

    @abstractmethod
    def validate(self, spec: SftRunSpec, context: SftExecutionContext) -> None:
        raise NotImplementedError

    @abstractmethod
    def dry_run(self, spec: SftRunSpec, context: SftExecutionContext) -> TrainingPlan:
        raise NotImplementedError

    @abstractmethod
    def train(
        self,
        spec: SftRunSpec,
        train_dataset: Any,
        eval_dataset: Any,
        context: SftExecutionContext,
    ) -> TrainingResult:
        raise NotImplementedError


class ContainerBuilder(NamedAdapter):
    @abstractmethod
    def render(self, spec: SftRunSpec) -> str:
        raise NotImplementedError

    @abstractmethod
    def create_context(
        self,
        spec: SftRunSpec,
        output_dir: Path | str,
        *,
        build_wheels: bool = False,
        extras: list[str] | None = None,
    ) -> Path:
        raise NotImplementedError


class SftRunManifestWriter(NamedAdapter):
    @abstractmethod
    def write(self, spec: SftRunSpec, model_artifacts: list[str]) -> Path:
        raise NotImplementedError


class SftSpecSource(NamedAdapter):
    @abstractmethod
    def load(self, uri: str | Path) -> SftRunSpec:
        raise NotImplementedError


class SftSpecWriter(NamedAdapter):
    @abstractmethod
    def write(self, path: Path, spec: SftRunSpec) -> Path:
        raise NotImplementedError


@dataclass(frozen=True)
class SftExecutionContext:
    fine_tune_strategy: FineTuneStrategy
    tracker: ExperimentTracker


@dataclass(frozen=True)
class TrainingPlan:
    platform: str
    model: str
    dataset_manifest: str
    formatter: str
    output_dir: str
    fine_tune: dict[str, Any]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "model": self.model,
            "dataset_manifest": self.dataset_manifest,
            "formatter": self.formatter,
            "output_dir": self.output_dir,
            "fine_tune": self.fine_tune,
            **self.details,
        }


@dataclass(frozen=True)
class TrainingResult:
    output_dir: Path
    model: Any = None
    processor: Any = None
    model_artifacts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
