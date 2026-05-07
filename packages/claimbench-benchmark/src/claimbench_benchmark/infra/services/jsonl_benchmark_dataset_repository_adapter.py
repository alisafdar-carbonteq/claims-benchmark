from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from claimbench_benchmark.application.ports.benchmark_port import (
    BenchmarkDatasetRepository,
    BenchmarkDatasetRepositoryFactory,
)
from claimbench_core.utils.jsonl import read_jsonl


class JsonlDatasetRepository(BenchmarkDatasetRepository):
    def __init__(self, dataset_path: Path | str) -> None:
        self.dataset_path = Path(dataset_path)

    def iter_samples(self) -> Iterator[dict[str, Any]]:
        yield from read_jsonl(self.dataset_path)


class JsonlDatasetRepositoryFactory(BenchmarkDatasetRepositoryFactory):
    def create(self, dataset_path: Path | str) -> BenchmarkDatasetRepository:
        return JsonlDatasetRepository(dataset_path)
