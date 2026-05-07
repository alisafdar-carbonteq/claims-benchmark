from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class ReviewRunCatalog(ABC):
    @abstractmethod
    def list_suites(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def suite_dir(self, suite_id: str) -> Path:
        raise NotImplementedError

    @abstractmethod
    def run_dir(self, suite_dir: Path, run_id: str) -> Path:
        raise NotImplementedError

    @abstractmethod
    def complete_run_dirs(self, suite_dir: Path) -> list[Path]:
        raise NotImplementedError

    @abstractmethod
    def run_config(self, run_dir: Path) -> dict[str, Any]:
        raise NotImplementedError


class DatasetSource(ABC):
    @abstractmethod
    def rows(self, dataset_path: Path) -> list[dict[str, Any]]:
        raise NotImplementedError


class PredictionSource(ABC):
    @abstractmethod
    def by_sample_id(self, run_dir: Path) -> dict[str, dict[str, Any]]:
        raise NotImplementedError


class MetricSource(ABC):
    @abstractmethod
    def by_sample_id(self, run_dir: Path) -> dict[str, dict[str, Any]]:
        raise NotImplementedError


class ReviewRecordStore(ABC):
    @abstractmethod
    def write(self, record_path: Path, record: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def latest(self, record_root: Path) -> dict[str, Any] | None:
        raise NotImplementedError


class PdfAssetStore(ABC):
    @abstractmethod
    def resolve(self, value: str | None) -> Path | None:
        raise NotImplementedError


class ScoringService(ABC):
    @abstractmethod
    def score(
        self,
        *,
        prediction: dict[str, Any] | None,
        ground_truth: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError
