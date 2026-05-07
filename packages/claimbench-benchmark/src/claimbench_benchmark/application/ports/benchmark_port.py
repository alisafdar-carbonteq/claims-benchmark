from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from claimbench_benchmark.domain.model_client_response import ModelClientResponse


class BenchmarkDatasetRepository(ABC):
    dataset_path: Path

    @abstractmethod
    def iter_samples(self) -> Iterator[dict[str, Any]]:
        raise NotImplementedError


class BenchmarkDatasetRepositoryFactory(ABC):
    @abstractmethod
    def create(self, dataset_path: Path | str) -> BenchmarkDatasetRepository:
        raise NotImplementedError


class InferenceTargetResolver(ABC):
    @abstractmethod
    def resolve_model_name(self, target: str) -> str:
        raise NotImplementedError


class ServingProvider(ABC):
    @abstractmethod
    def ensure_ready(self) -> None:
        raise NotImplementedError


class ModelClient(ABC):
    @abstractmethod
    def complete(
        self,
        *,
        prompt: str,
        image_paths: list[Path | str],
        request_id: str | None = None,
    ) -> ModelClientResponse:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> ModelClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class ProviderLatencyCollector(ABC):
    @abstractmethod
    def before_request(self) -> Any:
        raise NotImplementedError

    @abstractmethod
    def after_request(self, before: Any, response: ModelClientResponse) -> tuple[dict[str, Any], dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def summarize(
        self,
        server_records: list[dict[str, Any]],
        client_records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        raise NotImplementedError


class ResponseParser(ABC):
    @abstractmethod
    def parse(self, raw_text: str) -> Any:
        raise NotImplementedError


class Scorer(ABC):
    @abstractmethod
    def score(
        self,
        *,
        prediction: dict[str, Any] | None,
        ground_truth: dict[str, Any],
    ) -> Any:
        raise NotImplementedError


class BenchmarkRunStore(ABC):
    @abstractmethod
    def write_json(self, path: Path, value: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def append_jsonl(self, path: Path, row: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def write_jsonl(self, path: Path, rows: list[dict[str, Any]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def read_jsonl(self, path: Path | str) -> Iterator[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def write_category_metrics(self, path: Path, rows: list[dict[str, Any]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def write_null_field_metrics(
        self,
        path: Path,
        rows: list[dict[str, Any]],
        *,
        columns: tuple[str, ...],
    ) -> None:
        raise NotImplementedError


class InferenceProvider(ABC):
    name: str

    @abstractmethod
    def create_client(self) -> ModelClient:
        raise NotImplementedError

    @abstractmethod
    def latency_collector(self) -> ProviderLatencyCollector:
        raise NotImplementedError


@dataclass(frozen=True)
class InferenceProviderBundle:
    provider: InferenceProvider
    latency_collector: ProviderLatencyCollector

    def create_client(self) -> ModelClient:
        return self.provider.create_client()


class InferenceProviderFactory(ABC):
    @abstractmethod
    def create(self, settings: Any) -> InferenceProviderBundle:
        raise NotImplementedError
