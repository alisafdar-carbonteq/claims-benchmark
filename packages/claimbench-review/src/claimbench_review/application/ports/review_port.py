from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class ReviewRunCatalog(ABC):
    @abstractmethod
    def list_suites(self) -> list[dict[str, Any]]:
        raise NotImplementedError


class DatasetSource(ABC):
    @abstractmethod
    def rows(self, dataset_path: Path) -> list[dict[str, Any]]:
        raise NotImplementedError


class ReviewRecordStore(ABC):
    @abstractmethod
    def write(self, record_path: Path, record: dict[str, Any]) -> None:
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
